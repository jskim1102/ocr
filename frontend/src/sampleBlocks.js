const examples = [
  { text: "주간 점검 메모 · Release 2.4", box: [54, 48, 480, 100] },
  {
    text: "이번 주 배포는 11월 26일(목) 오후 2시입니다. 배포 전에 staging 에서 login · payment flow 를 다시 확인하고, 실패하면 rollback 스크립트를 바로 실행합니다. 자세한 일정은 Notion 의 Release calendar 를 보세요.",
    box: [54, 141, 763, 265],
  },
  {
    text: "항목\t담당\t마감\nAPI 응답 시간 측정\t박서연\t11/24\niOS 빌드 서명 갱신\tDaniel Cho\t11/25\n고객 공지 초안\t이준호\t11/26",
    box: [58, 324, 910, 552],
  },
];

export function sampleBlocks(width, height) {
  return examples.map(({ text, box: [left, top, right, bottom] }) => ({
    text,
    box: [
      Math.round(left * width / 1200), Math.round(top * height / 640),
      Math.round(right * width / 1200), Math.round(bottom * height / 640),
    ],
  }));
}
