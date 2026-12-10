import type { SVGProps } from 'react';

export type IconName =
  | 'align-left'
  | 'alert'
  | 'check'
  | 'chevron-down'
  | 'copy'
  | 'cpu'
  | 'download'
  | 'file'
  | 'file-check'
  | 'file-text'
  | 'info'
  | 'list'
  | 'refresh'
  | 'reset'
  | 'shield'
  | 'sparkles'
  | 'tag'
  | 'trash'
  | 'upload'
  | 'x';

type IconProps = Omit<SVGProps<SVGSVGElement>, 'children'> & {
  name: IconName;
  size?: number;
};

function IconPaths({ name }: { name: IconName }) {
  switch (name) {
    case 'file-text':
      return (
        <>
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
          <path d="M14 2v6h6M8 13h8M8 17h6" />
        </>
      );
    case 'align-left':
      return <path d="M4 6h16M4 12h11M4 18h14" />;
    case 'upload':
      return (
        <>
          <path d="M12 16V4M7 9l5-5 5 5" />
          <path d="M20 16.5a4.5 4.5 0 0 1-4.5 4.5h-7A4.5 4.5 0 0 1 4 16.5" />
        </>
      );
    case 'file':
      return (
        <>
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
          <path d="M14 2v6h6" />
        </>
      );
    case 'file-check':
      return (
        <>
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
          <path d="M14 2v6h6M9 15l2 2 4-4" />
        </>
      );
    case 'shield':
      return (
        <>
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" />
          <path d="m9 12 2 2 4-4" />
        </>
      );
    case 'sparkles':
      return (
        <>
          <path d="m12 3-1.2 3.2a2 2 0 0 1-1.2 1.2L6.5 8.5l3.1 1.1a2 2 0 0 1 1.2 1.2L12 14l1.2-3.2a2 2 0 0 1 1.2-1.2l3.1-1.1-3.1-1.1a2 2 0 0 1-1.2-1.2L12 3Z" />
          <path d="m5 15-.7 1.8a1 1 0 0 1-.6.6L2 18l1.7.6a1 1 0 0 1 .6.6L5 21l.7-1.8a1 1 0 0 1 .6-.6L8 18l-1.7-.6a1 1 0 0 1-.6-.6L5 15ZM19 14l.5 1.3a1 1 0 0 0 .6.6l1.4.6-1.4.6a1 1 0 0 0-.6.6L19 19l-.5-1.3a1 1 0 0 0-.6-.6l-1.4-.6 1.4-.6a1 1 0 0 0 .6-.6L19 14Z" />
        </>
      );
    case 'list':
      return (
        <>
          <path d="M8 6h13M8 12h13M8 18h13" />
          <path d="M3 6h.01M3 12h.01M3 18h.01" />
        </>
      );
    case 'copy':
      return (
        <>
          <rect x="9" y="9" width="13" height="13" rx="2" />
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
        </>
      );
    case 'download':
      return <path d="M12 3v12m0 0 4-4m-4 4-4-4M5 21h14" />;
    case 'refresh':
      return (
        <>
          <path d="M20 7h-5V2" />
          <path d="M20 7a9 9 0 1 0 2 8" />
        </>
      );
    case 'reset':
      return (
        <>
          <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
          <path d="M3 3v5h5" />
        </>
      );
    case 'tag':
      return (
        <>
          <path d="M20.6 13.6 11 4H4v7l9.6 9.6a2 2 0 0 0 2.8 0l4.2-4.2a2 2 0 0 0 0-2.8Z" />
          <path d="M7.5 7.5h.01" />
        </>
      );
    case 'cpu':
      return (
        <>
          <rect x="5" y="5" width="14" height="14" rx="2" />
          <rect x="9" y="9" width="6" height="6" />
          <path d="M9 1v4M15 1v4M9 19v4M15 19v4M19 9h4M19 14h4M1 9h4M1 14h4" />
        </>
      );
    case 'chevron-down':
      return <path d="m6 9 6 6 6-6" />;
    case 'trash':
      return (
        <>
          <path d="M3 6h18M8 6V4h8v2M19 6l-1 15H6L5 6M10 11v6M14 11v6" />
        </>
      );
    case 'check':
      return <path d="m5 12 4 4L19 6" />;
    case 'alert':
      return (
        <>
          <path d="M10.3 2.9 1.8 17a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 2.9a2 2 0 0 0-3.4 0Z" />
          <path d="M12 9v4M12 17h.01" />
        </>
      );
    case 'info':
      return (
        <>
          <circle cx="12" cy="12" r="10" />
          <path d="M12 11v5M12 8h.01" />
        </>
      );
    case 'x':
      return <path d="m6 6 12 12M18 6 6 18" />;
  }
}

export function Icon({ name, size = 18, className, ...props }: IconProps) {
  return (
    <svg
      aria-hidden="true"
      className={className}
      fill="none"
      height={size}
      viewBox="0 0 24 24"
      width={size}
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.8"
      {...props}
    >
      <IconPaths name={name} />
    </svg>
  );
}
