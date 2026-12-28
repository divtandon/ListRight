/** The logo (crop corners around a check: cut out, then confirmed) and the label's barcode. Both decoration. */
export function Logo() {
  return (
    <svg viewBox="0 0 40 40" aria-hidden="true">
      <path d="M2 12V2h10M28 2h10v10M38 28v10H28M12 38H2V28" fill="none" stroke="currentColor" strokeWidth="3.5" />
      <path d="M12 21l6 6 11-13" fill="none" stroke="#D79119" strokeWidth="4" />
    </svg>
  )
}

const BARS = [2, 8, 11, 18, 24, 27, 35, 38, 44, 52, 55, 61, 66, 74, 77, 83, 90, 94, 100, 104, 112, 115, 122, 128, 131, 139, 144,
  148, 155, 160, 164, 171, 176, 182, 185, 193, 197, 203, 209, 212, 219, 226, 230, 236, 241, 248, 252, 258, 264, 268, 276]

export function Barcode() {
  return (
    <svg className="barcode" viewBox="0 0 280 56" preserveAspectRatio="none" aria-hidden="true">
      <path d={BARS.map((x) => `M${x} 0v56`).join('')} stroke="#2F3032" strokeWidth="3" />
    </svg>
  )
}
