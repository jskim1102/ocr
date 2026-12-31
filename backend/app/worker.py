import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import traceback
from concurrent.futures import Future
from multiprocessing.connection import wait
from queue import Empty, SimpleQueue
from threading import TIMEOUT_MAX, Lock, Thread

logger = logging.getLogger(__name__)
PR_SET_PDEATHSIG = 1


class ModelLoadError(Exception):
    pass


def _failure(exc, *, include_message=False):
    detail = type(exc).__name__
    # Download and load errors are safe to quote. Inference errors can contain image text.
    if include_message:
        detail = f"{detail}: {exc}"
    return False, (detail, "".join(traceback.format_tb(exc.__traceback__)))


def _download(connection, downloader):
    with connection:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            downloader()
        except Exception as exc:
            connection.send(_failure(exc, include_message=True))
        else:
            connection.send((True, None))


def _exit_with_parent(parent_pid):
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))
        if os.getppid() != parent_pid:  # The parent died before prctl was installed.
            os._exit(1)


def _serve(connection, loader, parent_pid):
    with connection:
        try:
            _exit_with_parent(parent_pid)
            engine = loader(lambda status: connection.send((None, status)))
            device = engine.device
        except Exception as exc:
            connection.send(_failure(exc, include_message=True))
            return
        connection.send((True, device))

        while True:
            try:
                data = connection.recv()
            except EOFError:
                return
            if data is None:
                return
            try:
                reply = True, engine.recognize(data)
            except Exception as exc:
                reply = _failure(exc)
            connection.send(reply)
            del data, reply


def _receive(connection, on_status=None):
    ok, value = connection.recv()
    while ok is None and on_status is not None:
        on_status(value)
        ok, value = connection.recv()
    if not ok:
        detail, stack = value
        raise RuntimeError(f"{detail}\n{stack}")
    return value


class ModelWorker:
    def __init__(self, loader, idle_seconds, *, downloader=None):
        self._loader = loader
        self._idle_seconds = idle_seconds
        self._jobs = SimpleQueue()
        self._lock = Lock()
        self._closed = False
        self._process = None
        self._connection = None
        self._device = None
        self.gpu_status = None
        self.model_downloaded = False
        self._dispatcher = Thread(target=self._run, args=(downloader,), name="ocr-dispatcher", daemon=True)
        self._dispatcher.start()

    @property
    def device(self):
        process = self._process
        if process is not None and not wait([process.sentinel], timeout=0):
            return self._device
        return None

    def submit(self, data):
        with self._lock:
            if self._closed:
                raise RuntimeError("OCR worker is closed")
            future = Future()
            self._jobs.put((future, data))
            return future

    def _start_child(self, name, target, *args):
        ctx = multiprocessing.get_context("spawn")
        with self._lock:
            if self._closed:
                raise RuntimeError("OCR worker is closed")
            parent, child = ctx.Pipe()
            with child:
                process = ctx.Process(name=name, target=target, args=(child, *args))
                try:
                    process.start()
                except Exception:
                    parent.close()
                    raise
            self._process, self._connection = process, parent
        return _receive(parent, self._set_gpu_status)

    def _set_gpu_status(self, status):
        self.gpu_status = status

    def _stop_child(self):
        process = self._process
        if process is None:
            return
        self._device = None
        self.gpu_status = None
        try:
            self._connection.send(None)
        except OSError:
            pass  # The child already exited.
        self._connection.close()
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
        self._connection = self._process = None

    def _recognize(self, data):
        if self.device is None:
            self._stop_child()
            try:
                self._device = self._start_child("ocr-model", _serve, self._loader, os.getpid())
            except Exception as exc:
                self._stop_child()
                raise ModelLoadError() from exc
        try:
            self._connection.send(data)
            return _receive(self._connection)
        except (EOFError, OSError):
            self._stop_child()
            raise

    def _next_job(self):
        if self._process is not None:
            remaining = self._idle_seconds
            while remaining > 0:
                timeout = min(remaining, int(TIMEOUT_MAX))
                try:
                    return self._jobs.get(timeout=timeout)
                except Empty:
                    remaining -= timeout
            self._stop_child()
        return self._jobs.get()

    def _download_models(self, downloader):
        try:
            self._start_child("ocr-download", _download, downloader)
        except Exception:
            if not self._closed:
                logger.exception("OCR model download failed")
            return False
        finally:
            self._stop_child()
        return True

    def _run(self, downloader):
        try:
            if downloader is not None:
                self.model_downloaded = self._download_models(downloader)
            for future, data in iter(self._next_job, None):
                if future.set_running_or_notify_cancel():
                    try:
                        if self._closed:
                            raise RuntimeError("OCR worker is closed")
                        future.set_result(self._recognize(data))
                    except Exception as exc:
                        stage = "model loading" if isinstance(exc, ModelLoadError) else "inference"
                        logger.exception("OCR %s failed", stage)
                        future.set_exception(exc)
                del future, data  # Release the last upload and result while idle.
        finally:
            self._stop_child()

    def close(self):
        with self._lock:
            self._closed = True
            self._jobs.put(None)
        self._dispatcher.join(timeout=0.2)
        # Interrupt blocked IPC during download, load or inference.
        process = self._process
        if process is not None and not wait([process.sentinel], timeout=0):
            process.kill()
        self._dispatcher.join()
