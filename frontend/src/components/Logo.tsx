/** The Full Sight mark: an eye (it reads your documents) around a waveform
 *  (it hears your meeting). Inherits currentColor so it works on any ground. */
export function LogoMark({ size = 20 }: { size?: number }) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="none" aria-hidden="true">
      <path
        d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <g stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
        <line x1="9" y1="10" x2="9" y2="14" />
        <line x1="12" y1="7.3" x2="12" y2="16.7" />
        <line x1="15" y1="9" x2="15" y2="15" />
      </g>
    </svg>
  );
}
