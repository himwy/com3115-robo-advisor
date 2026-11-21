import { useEffect, useRef, useState } from "react";
import { useProfileState } from "./hooks/useProfileState";
import type { ProfileStore } from "./hooks/useProfileState";
import { VIEWS, hrefFor, viewFromHash } from "./nav";
import type { ViewId } from "./nav";
import { BacktestView } from "./views/BacktestView";
import { DisclosuresView } from "./views/DisclosuresView";
import { MarketView } from "./views/MarketView";
import { ModelView } from "./views/ModelView";
import { PortfolioView } from "./views/PortfolioView";
import { ProfileView } from "./views/ProfileView";

/**
 * The application shell: a thin top bar, one view at a time, and a footer that
 * is always visible. The current view lives in the URL hash so that links and
 * the back button work without a router library.
 */
export default function App() {
  const [view, setView] = useState<ViewId>(() => viewFromHash(window.location.hash));
  const store = useProfileState();
  const main = useRef<HTMLElement>(null);
  const firstRender = useRef(true);

  useEffect(() => {
    const onHashChange = () => setView(viewFromHash(window.location.hash));
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    document.title = `${VIEWS.find((v) => v.id === view)?.label ?? "Harbour"} | Harbour`;
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    window.scrollTo({ top: 0 });
    main.current?.focus({ preventScroll: true });
  }, [view]);

  return (
    <>
      <a
        className="skip-link"
        href={hrefFor(view)}
        onClick={(event) => {
          event.preventDefault();
          main.current?.focus();
        }}
      >
        Skip to content
      </a>
      <header className="topbar">
        <div className="topbar__inner">
          <a className="wordmark" href={hrefFor("profile")}>
            Harbour
          </a>
          <nav aria-label="Main">
            <ul className="nav">
              {VIEWS.map((v) => (
                <li key={v.id}>
                  <a className="nav__link" href={hrefFor(v.id)} aria-current={v.id === view ? "page" : undefined}>
                    {v.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>
      <main ref={main} className="page" tabIndex={-1}>
        <div key={view} className="view">
          <CurrentView view={view} store={store} />
        </div>
      </main>
      <footer className="footer">
        <div className="footer__inner">Educational prototype for COM3115. Not investment advice.</div>
      </footer>
    </>
  );
}

function CurrentView({ view, store }: { view: ViewId; store: ProfileStore }) {
  switch (view) {
    case "profile":
      return <ProfileView store={store} />;
    case "portfolio":
      return <PortfolioView store={store} />;
    case "backtest":
      return <BacktestView />;
    case "market":
      return <MarketView />;
    case "model":
      return <ModelView />;
    case "disclosures":
      return <DisclosuresView />;
  }
}
