function StrokeIcon({ children, ...props }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      {children}
    </svg>
  );
}

export function SendIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M12 19V5" />
      <path d="m5 12 7-7 7 7" />
    </StrokeIcon>
  );
}

export function StopIcon(props) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false" {...props}>
      <rect x="6.5" y="6.5" width="11" height="11" rx="2.2" />
    </svg>
  );
}

export function SunIcon(props) {
  return (
    <StrokeIcon {...props}>
      <circle cx="12" cy="12" r="4.2" />
      <path d="M12 2.5v2M12 19.5v2M4.4 4.4l1.4 1.4M18.2 18.2l1.4 1.4M2.5 12h2M19.5 12h2M4.4 19.6l1.4-1.4M18.2 5.8l1.4-1.4" />
    </StrokeIcon>
  );
}

export function MoonIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5a8.5 8.5 0 1 0 10.7 10.7Z" />
    </StrokeIcon>
  );
}

export function SidebarIcon(props) {
  return (
    <StrokeIcon {...props}>
      <rect x="3.25" y="4.25" width="17.5" height="15.5" rx="3.25" />
      <path d="M9.25 4.25v15.5" />
      <path d="M6 8h.75M6 12h.75M6 16h.75" />
    </StrokeIcon>
  );
}

export function CloseIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="m6 6 12 12M18 6 6 18" />
    </StrokeIcon>
  );
}

export function TrashIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M4 6.5h16" />
      <path d="M9 6.5v-2h6v2" />
      <path d="m6.5 6.5.8 12.2A2.2 2.2 0 0 0 9.5 20.9h5a2.2 2.2 0 0 0 2.2-2.2l.8-12.2" />
      <path d="M10 10.5v6M14 10.5v6" />
    </StrokeIcon>
  );
}

export function CopyIcon(props) {
  return (
    <StrokeIcon {...props}>
      <rect x="8" y="8" width="13" height="13" rx="2.8" />
      <path d="M7 16H5.5A2.5 2.5 0 0 1 3 13.5v-8A2.5 2.5 0 0 1 5.5 3h8A2.5 2.5 0 0 1 16 5.5V7" />
    </StrokeIcon>
  );
}

export function CheckIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="m5 12.5 4.5 4.5L19 6.5" />
    </StrokeIcon>
  );
}

export function SparkIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M12 3.5 13.8 8.2 18.5 10l-4.7 1.8L12 16.5l-1.8-4.7L5.5 10l4.7-1.8L12 3.5Z" />
      <path d="m19 14 .8 2.2L22 17l-2.2.8L19 20l-.8-2.2L16 17l2.2-.8L19 14Z" />
    </StrokeIcon>
  );
}

export function InfoIcon(props) {
  return (
    <StrokeIcon {...props}>
      <circle cx="12" cy="12" r="8.75" />
      <path d="M12 11v5M12 8h.01" />
    </StrokeIcon>
  );
}

export function AlertIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M10.3 3.9 2.4 17.5a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" />
      <path d="M12 9v4M12 16.5h.01" />
    </StrokeIcon>
  );
}

export function PlusIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M12 5v14M5 12h14" />
    </StrokeIcon>
  );
}

export function GhostIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M5 21V10a7 7 0 0 1 14 0v11l-3-2-2 2-2-2-2 2-2-2-3 2Z" />
      <path d="M9 10h.01M15 10h.01" />
    </StrokeIcon>
  );
}

export function PencilIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M4 20h4L18.5 9.5a2.1 2.1 0 0 0-3-3L5 17v3Z" />
      <path d="m13.5 8.5 3 3" />
    </StrokeIcon>
  );
}

export function ChevronRightIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="m9 5.5 6.5 6.5L9 18.5" />
    </StrokeIcon>
  );
}

export function TrainIcon(props) {
  return (
    <StrokeIcon {...props}>
      <rect x="5" y="3.5" width="14" height="14" rx="3.5" />
      <path d="M5 11.5h14M9 7h6" />
      <circle cx="9" cy="15" r=".9" fill="currentColor" stroke="none" />
      <circle cx="15" cy="15" r=".9" fill="currentColor" stroke="none" />
      <path d="m7.5 21 2-3.5M16.5 21l-2-3.5" />
    </StrokeIcon>
  );
}

export function BusIcon(props) {
  return (
    <StrokeIcon {...props}>
      <rect x="4.5" y="3.5" width="15" height="14.5" rx="3" />
      <path d="M4.5 10.5h15M8.5 3.5v7M15.5 3.5v7" />
      <circle cx="8.5" cy="18.5" r="1.5" />
      <circle cx="15.5" cy="18.5" r="1.5" />
    </StrokeIcon>
  );
}

export function AutoIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M4 16v-3.8l2-4.2h12l2 4.2V16" />
      <path d="M3 16h18M7 12h10" />
      <circle cx="7.5" cy="17.5" r="1.5" />
      <circle cx="16.5" cy="17.5" r="1.5" />
    </StrokeIcon>
  );
}

export function CabIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M4 16v-3.8l2-4.2h12l2 4.2V16" />
      <path d="M3 16h18M9 8V5h6v3" />
      <circle cx="7.5" cy="17.5" r="1.5" />
      <circle cx="16.5" cy="17.5" r="1.5" />
    </StrokeIcon>
  );
}

export function WalkIcon(props) {
  return (
    <StrokeIcon {...props}>
      <circle cx="13" cy="4.5" r="2" />
      <path d="m10.5 21 2.2-5.5-2.2-3.2 1.8-4.8 3.4 2.4 3.3 1" />
      <path d="m12.7 15.5 3.3 2.2 1 3.3" />
    </StrokeIcon>
  );
}

export function CpuIcon(props) {
  return (
    <StrokeIcon {...props}>
      <rect x="7" y="7" width="10" height="10" rx="2.5" />
      <rect x="10" y="10" width="4" height="4" rx="1" />
      <path d="M9.5 3v3.5M14.5 3v3.5M9.5 17.5V21M14.5 17.5V21M3 9.5h3.5M3 14.5h3.5M17.5 9.5H21M17.5 14.5H21" />
    </StrokeIcon>
  );
}

export function LockIcon(props) {
  return (
    <StrokeIcon {...props}>
      <rect x="4.5" y="10" width="15" height="10.5" rx="2.8" />
      <path d="M8 10V7a4 4 0 0 1 8 0v3" />
      <path d="M12 14v2.5" />
    </StrokeIcon>
  );
}

export function ShieldCheckIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M12 3.2 5.5 6v5.1c0 4.4 2.8 7.5 6.5 9.7 3.7-2.2 6.5-5.3 6.5-9.7V6L12 3.2Z" />
      <path d="m9 11.7 2 2 4-4.2" />
    </StrokeIcon>
  );
}

export function ClockIcon(props) {
  return (
    <StrokeIcon {...props}>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 7v5.2l3.4 2" />
    </StrokeIcon>
  );
}

export function IndianRupeeIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M6 3h12M6 8h12" />
      <path d="m6 13 8.5 8" />
      <path d="M6 13h3" />
      <path d="M9 13c6.667 0 6.667-10 0-10" />
    </StrokeIcon>
  );
}

export function ArrowsLeftRightIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M4 7h15M15 3l4 4-4 4M20 17H5M9 21l-4-4 4-4" />
    </StrokeIcon>
  );
}

export function HomeIcon(props) {
  return (
    <StrokeIcon {...props}>
      <path d="M4 10.5 12 4l8 6.5" />
      <path d="M6 9.5V20h12V9.5" />
      <path d="M10 20v-5h4v5" />
    </StrokeIcon>
  );
}
