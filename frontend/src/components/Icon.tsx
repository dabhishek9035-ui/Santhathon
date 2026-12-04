const shapes = {
  scan: "M8 3H4v4m12-4h4v4M4 17v4h4m12-4v4h-4M5 12h14",
  history: "M3 10a9 9 0 1 1 1 7M3 4v6h6m3-3v6l4 2",
  book: "M12 6c-3-2-6-2-9-1v14c3-1 6-1 9 1 3-2 6-2 9-1V5c-3-1-6-1-9 1zm0 0v14",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
  arrow: "M4 12h15m-6-6 6 6-6 6",
  info: "M12 11v6m0-10v.1M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0",
  chat: "M20 14a3 3 0 0 1-3 3H9l-5 4V6a3 3 0 0 1 3-3h10a3 3 0 0 1 3 3zm-12-5h8m-8 4h5",
  close: "m6 6 12 12m0-12L6 18",
  download: "M12 3v13m-5-5 5 5 5-5M4 18v3h16v-3",
  shield: "m12 2 8 3v6c0 5-4 8-8 11-4-3-8-6-8-11V5zm-4 9 3 3 5-6",
  layers: "m12 3 9 5-9 5-9-5zm-9 10 9 5 9-5m-18 5 9 5 9-5",
  lens: "M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0",
  image: "M3 4h18v16H3zm1 13 5-6 4 4 3-3 4 5M15 8h.1",
};
export function Icon({
  name,
  size = 19,
}: {
  name: keyof typeof shapes;
  size?: number;
}) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={shapes[name]} />
    </svg>
  );
}
