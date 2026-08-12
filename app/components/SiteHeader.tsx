import Link from "next/link";

const links = [
  ["CV", "/cv"],
  ["Projects", "/projects"],
  ["Blog", "/blog"],
] as const;

export function SiteHeader() {
  return (
    <header className="site-header">
      <div className="shell header-inner">
        <Link className="wordmark" href="/" aria-label="Xiaowei home">
          <span className="wordmark-mark">XW</span>
          <span>Xiaowei</span>
        </Link>
        <nav className="main-nav" aria-label="Main navigation">
          {links.map(([label, href]) => (
            <Link key={href} href={href}>
              {label}
            </Link>
          ))}
          <span className="nav-github" title="Add a GitHub username to enable this link">
            GitHub · TBD
          </span>
        </nav>
      </div>
    </header>
  );
}
