// Inline line icons (24×24, stroke = currentColor), drawn for this app.
const PATHS: Record<string, string> = {
  ask: 'M4 5h16v11H9l-5 4z',
  logout: 'M10 4H5v16h5 M15 8l4 4-4 4 M19 12H9',
  summary: 'M5 4h14v16H5z M8 8h8 M8 12h8 M8 16h5',
  shield: 'M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z M9 12l2 2 4-4',
  send: 'M5 12h13 M13 6l6 6-6 6',
  stop: 'M7 7h10v10H7z',
  sun: 'M12 4V2 M12 22v-2 M4 12H2 M22 12h-2 M5.6 5.6 4.2 4.2 M19.8 19.8l-1.4-1.4 M5.6 18.4l-1.4 1.4 M19.8 4.2l-1.4 1.4 M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z',
  moon: 'M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z',
  clock: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z M12 7v5l3 2',
  change: 'M4 8h13l-3-3 M20 16H7l3 3',
  lock: 'M6 11h12v9H6z M8 11V8a4 4 0 0 1 8 0v3',
  check: 'M5 12l4 4 10-10',
  alert: 'M12 4l9 16H3z M12 10v4 M12 17v.5',
  copy: 'M8 8h11v12H8z M5 16V4h11',
  mail: 'M3 6h18v12H3z M3 7l9 6 9-6',
  search: 'M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14z M20 20l-4-4',
  globe: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z M3 12h18 M12 3c2.5 2.5 3.5 5.5 3.5 9s-1 6.5-3.5 9c-2.5-2.5-3.5-5.5-3.5-9s1-6.5 3.5-9z',
  wifiOff: 'M3 3l18 18 M8.5 16.5a5 5 0 0 1 7 0 M5 12.5a10 10 0 0 1 4-2.3 M19 12.5a10 10 0 0 0-2.6-1.8 M12 20h.01',
  plus: 'M12 5v14 M5 12h14',
  up: 'M12 19V5 M6 11l6-6 6 6',
  menu: 'M4 7h16 M4 12h16 M4 17h16',
  close: 'M6 6l12 12 M18 6L6 18',
  trash: 'M5 7h14 M10 7V4h4v3 M7 7l1 13h8l1-13',
  chat: 'M5 5h14v10H10l-5 4z',
  calendar: 'M4 6h16v14H4z M4 10h16 M8 3v4 M16 3v4',
  settings: 'M4 7h10 M18 7h2 M4 17h4 M12 17h8 M14 5v4 M8 15v4',
  chevron: 'M7 10l5 5 5-5',
  inbox: 'M4 13l3-8h10l3 8v6H4z M4 13h5l1 2h4l1-2h5',
  user: 'M12 4a4 4 0 1 0 0 8 4 4 0 0 0 0-8z M4 20c1.5-3.5 4.5-5 8-5s6.5 1.5 8 5',
  folder: 'M3 6h6l2 2h10v11H3z',
  unfile: 'M3 6h6l2 2h10v11H3z M9 13.5h6',
  more: 'M6 11a1 1 0 1 0 0 2 1 1 0 0 0 0-2z M12 11a1 1 0 1 0 0 2 1 1 0 0 0 0-2z M18 11a1 1 0 1 0 0 2 1 1 0 0 0 0-2z',
  back: 'M19 12H5 M11 6l-6 6 6 6',
  next: 'M10 7l5 5-5 5',
};

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 18, label }: { name: IconName; size?: number; label?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={label ? undefined : true}
      role={label ? 'img' : undefined}
      aria-label={label}
      className="icon"
    >
      {PATHS[name].split(' M').map((d, i) => (
        <path key={i} d={i === 0 ? d : `M${d}`} />
      ))}
    </svg>
  );
}
