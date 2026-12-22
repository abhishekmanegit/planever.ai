import BrandMark from "./BrandMark";
import {
  BusIcon,
  ChevronRightIcon,
  ClockIcon,
  CpuIcon,
  IndianRupeeIcon,
  MoonIcon,
  SendIcon,
  SunIcon,
  TrainIcon,
} from "./Icons";

const TICKER_ITEMS = [
  "Hatkangale → Tirupati",
  "Pune → Tirupati",
  "Renigunta → Tirumala",
  "Trains",
  "Buses",
  "Autos",
  "Last-mile walks",
  "Java",
  "Databases",
  "Algorithms",
  "Operating systems",
  "Local model",
  "No API keys",
];

function ArrowIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" aria-hidden="true" focusable="false">
      <path
        d="M3 10h13M11 4.5 16.5 10 11 15.5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function HeroBackdrop() {
  return (
    <svg viewBox="0 0 460 460" fill="none" aria-hidden="true" focusable="false">
      <g stroke="currentColor" strokeWidth="1.2">
        <circle cx="230" cy="230" r="212" strokeDasharray="1 10" />
        <circle cx="230" cy="230" r="164" strokeDasharray="1 10" opacity=".75" />
        <path
          d="M230 58 254 106h-14l24 48h-18l30 64h-22l36 78H140l36-78h-22l30-64h-18l24-48h-14Z"
          opacity=".6"
        />
        <path
          d="M92 384c60-34 106-14 152-52s96-78 164-64"
          strokeDasharray="4 8"
          opacity=".8"
        />
      </g>
    </svg>
  );
}

function JourneyPreview() {
  return (
    <article className="journey-card">
      <header className="journey-card-head">
        <div>
          <span className="journey-kicker">Sample journey</span>
          <h2 aria-label="Hatkanagale to Tirupati">
            Hatkanagale <span className="journey-route-arrow" aria-hidden="true">→</span>{" "}
            Tirupati
          </h2>
        </div>
        <div className="journey-seal" aria-hidden="true">
          <BrandMark />
          <span>
            Local
            <br />
            plan
          </span>
        </div>
      </header>

      <div className="journey-options">
        <section className="journey-option journey-option-primary">
          <div className="journey-option-head">
            <span className="journey-tag">Fastest</span>
            <h3>Train + Bus</h3>
            <span className="journey-changes">2 changes</span>
          </div>
          <ol className="journey-legs">
            <li>
              <span className="journey-leg-icon train" aria-hidden="true">
                <TrainIcon />
              </span>
              <div>
                <strong>Hatkanagale → Miraj Junction</strong>
                <span>Train · 53 min · ₹70</span>
              </div>
            </li>
            <li>
              <span className="journey-leg-icon train" aria-hidden="true">
                <TrainIcon />
              </span>
              <div>
                <strong>Miraj Junction → Hubballi</strong>
                <span>Train · 5h 08m · ₹300</span>
              </div>
            </li>
            <li>
              <span className="journey-leg-icon bus" aria-hidden="true">
                <BusIcon />
              </span>
              <div>
                <strong>Hubballi → Tirupati</strong>
                <span>Bus · 8h 36m · ₹950</span>
              </div>
            </li>
          </ol>
          <div className="journey-totals">
            <span>
              <ClockIcon />
              14h 37m
            </span>
            <span>
              <IndianRupeeIcon />
              1,320
            </span>
          </div>
        </section>

        <section className="journey-option journey-option-alt">
          <div className="journey-option-head">
            <span className="journey-tag">Cheapest</span>
            <h3>Direct train</h3>
            <span className="journey-changes">0 changes</span>
          </div>
          <p>Haripriya Express 17416 · 20h 13m · ₹445</p>
          <div className="journey-totals">
            <span>
              <ClockIcon />
              20h 13m
            </span>
            <span>
              <IndianRupeeIcon />
              445
            </span>
          </div>
        </section>
      </div>

      <footer className="journey-card-foot">
        <span>Indicative estimate. Confirm live schedules before travelling.</span>
        <a href="#/planner">
          Open planner
          <ChevronRightIcon />
        </a>
      </footer>
    </article>
  );
}

function PlannerPreview() {
  return (
    <div className="preview-card planner-preview">
      <div className="preview-head">
        <span>Route planner</span>
        <span className="preview-chip">Family · Cheapest</span>
      </div>
      <p className="planner-preview-query">
        “cheapest family route from Hatkangale to Tirupati”
      </p>
      <div className="pp-route is-selected">
        <div className="pp-route-top">
          <span className="pp-tag">Best match</span>
          <strong>Direct train</strong>
          <span>0 changes</span>
        </div>
        <div className="pp-route-metrics">
          <span>20h 13m</span>
          <span>₹445</span>
          <span>Haripriya Express 17416</span>
        </div>
      </div>
      <div className="pp-route">
        <div className="pp-route-top">
          <strong>Train + Bus</strong>
          <span>2 changes</span>
        </div>
        <div className="pp-route-metrics">
          <span>14h 37m</span>
          <span>₹1,320</span>
          <span>Train → Train → Bus</span>
        </div>
      </div>
      <div className="preview-foot">
        <span>Ranked by cost, comfort and transfers</span>
        <span>Indicative</span>
      </div>
    </div>
  );
}

function TutorPreview() {
  return (
    <div className="preview-card tutor-preview">
      <div className="preview-head">
        <span className="preview-brand">
          <span className="preview-mark" aria-hidden="true">
            <BrandMark />
          </span>
          AI tutor
        </span>
        <span className="preview-chip">Local model</span>
      </div>
      <div className="tutor-bubble user">Explain database indexing.</div>
      <div className="tutor-bubble assistant">
        <span className="tutor-author">Planever.ai</span>
        <p>
          An index is a lookup structure that helps a database find rows without scanning
          the whole table — like the index at the back of a book.
        </p>
        <div className="tutor-snippet">
          <span>B-tree</span>
          <span>Lookup: O(log n)</span>
          <span>Cost: extra writes</span>
        </div>
      </div>
      <div className="tutor-composer" aria-hidden="true">
        <span>Ask a follow-up…</span>
        <span className="tutor-send">
          <SendIcon />
        </span>
      </div>
    </div>
  );
}

function Ticker() {
  return (
    <div className="home-ticker" aria-hidden="true">
      <div className="home-ticker-track">
        {[0, 1].map((copyIndex) => (
          <div className="home-ticker-group" key={copyIndex}>
            {TICKER_ITEMS.map((item) => (
              <span className="home-ticker-item" key={`${copyIndex}-${item}`}>
                {item}
              </span>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

export default function HomePage({ theme, health, onToggleTheme }) {
  const year = new Date().getFullYear();
  const modelLabel = health
    ? `${health.device?.toUpperCase() || "CPU"} · ${health.stage?.toUpperCase() || "SFT"}`
    : "";

  return (
    <div className="home" id="top">
      <a className="skip-link" href="#home-main">
        Skip to content
      </a>

      <header className="home-header">
        <div className="home-container home-header-inner">
          <a className="home-brand" href="#top" aria-label="Planever.ai home">
            <span className="brand-mark" aria-hidden="true">
              <BrandMark />
            </span>
            <span className="home-brand-name">Planever.ai</span>
          </a>

          <nav className="home-nav" aria-label="Homepage sections">
            <a href="#route-planner">Route planner</a>
            <a href="#ai-tutor">AI tutor</a>
            <a href="#how-it-works">How it works</a>
            <a href="#local">Local by design</a>
          </nav>

          <div className="home-header-actions">
            <button
              type="button"
              className="home-theme-toggle"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? <SunIcon /> : <MoonIcon />}
            </button>
            <a className="home-cta home-cta-small" href="#/planner">
              Open workspace
            </a>
          </div>
        </div>
      </header>

      <main className="home-main" id="home-main">
        <section className="home-hero" aria-labelledby="home-title">
          <div className="home-container home-hero-grid">
            <div className="home-hero-copy">
              <p className="home-eyebrow">
                <span className="home-eyebrow-dot" aria-hidden="true" />
                A local-first workspace for Indian travel and computer science
              </p>
              <h1 className="home-title" id="home-title">
                Plan the journey.
                <span className="home-title-accent">
                  Learn the <em>craft.</em>
                </span>
              </h1>
              <p className="home-lede">
                Compare trains, buses and last-mile legs across India in plain language.
                Ask computer-science questions too, answered by a small model that runs on
                your own machine. No account, no cloud.
              </p>
              <div className="home-hero-actions">
                <a className="home-cta" href="#/planner">
                  Plan my route
                  <ArrowIcon />
                </a>
                <a className="home-link-cta" href="#/chat">
                  Ask the tutor
                  <ChevronRightIcon />
                </a>
              </div>
              <div className="home-hero-meta">
                <span
                  className={`home-model-status ${health ? "is-online" : "is-offline"}`}
                >
                  <span
                    className={`home-status-dot ${health ? "online" : "offline"}`}
                    aria-hidden="true"
                  />
                  {health
                    ? `Local model ready · ${modelLabel}`
                    : "Local model offline — start the server"}
                </span>
                <span>Chats stay in this browser.</span>
              </div>
            </div>

            <div className="home-hero-visual">
              <div className="home-hero-art" aria-hidden="true">
                <HeroBackdrop />
              </div>
              <JourneyPreview />
            </div>
          </div>
        </section>

        <Ticker />

        <section className="home-section home-tools" aria-labelledby="tools-title">
          <div className="home-container">
            <header className="home-section-head">
              <p className="home-section-label">What’s inside</p>
              <h2 id="tools-title">Two tools. One quiet place to think.</h2>
              <p>
                Planever.ai keeps travel planning and study in the same calm workspace —
                both grounded, both yours.
              </p>
            </header>

            <article
              className="home-feature"
              id="route-planner"
              aria-labelledby="route-planner-title"
            >
              <div className="home-feature-copy">
                <p className="home-section-label">Route planner</p>
                <h3 id="route-planner-title">
                  Every leg, from your door to the temple steps.
                </h3>
                <p>
                  Type a trip the way you’d say it, or enter two places. Planever stitches
                  together trains, buses, autos and walking, then ranks the alternatives
                  by what matters to you.
                </p>
                <ul className="home-points">
                  <li>Fastest, cheapest, fewest changes and comfortable views.</li>
                  <li>Traveler profiles for families, seniors and budget trips.</li>
                  <li>Avoid buses, trains, autos or cabs — or describe it in a sentence.</li>
                  <li>Time, fare, changes and confidence, leg by leg.</li>
                </ul>
                <a className="home-text-link" href="#/planner">
                  Open route planner
                  <ArrowIcon />
                </a>
              </div>
              <div className="home-feature-visual" aria-hidden="true">
                <PlannerPreview />
              </div>
            </article>

            <article
              className="home-feature home-feature-reverse"
              id="ai-tutor"
              aria-labelledby="ai-tutor-title"
            >
              <div className="home-feature-copy">
                <p className="home-section-label">AI tutor</p>
                <h3 id="ai-tutor-title">Answers that stay on your machine.</h3>
                <p>
                  Ask about Java, databases, algorithms or operating systems. The tutor
                  explains in plain language, keeps the thread, and can check Wikipedia or
                  Tavily when you turn web search on.
                </p>
                <ul className="home-points">
                  <li>A local model generates the answer on this machine.</li>
                  <li>Chats are saved in this browser; delete them whenever you like.</li>
                  <li>Ghost Chat keeps a temporary conversation out of history.</li>
                  <li>Code blocks, tables and Markdown for technical answers.</li>
                </ul>
                <a className="home-text-link" href="#/chat">
                  Start a conversation
                  <ArrowIcon />
                </a>
              </div>
              <div className="home-feature-visual" aria-hidden="true">
                <TutorPreview />
              </div>
            </article>
          </div>
        </section>

        <section className="home-steps-section" id="how-it-works" aria-labelledby="steps-title">
          <div className="home-container">
            <header className="home-section-head">
              <p className="home-section-label">How it works</p>
              <h2 id="steps-title">From a sentence to a plan.</h2>
              <p>
                Three steps on the planner. The tutor works the same way: ask, read,
                refine.
              </p>
            </header>
            <ol className="home-steps">
              <li>
                <span className="home-step-marker" aria-hidden="true">
                  1
                </span>
                <h3>Say where you’re going</h3>
                <p>
                  Enter a start and destination, or describe the trip: “cheapest family
                  route from Hatkangale to Tirupati avoiding buses.”
                </p>
              </li>
              <li>
                <span className="home-step-marker" aria-hidden="true">
                  2
                </span>
                <h3>Compare the real options</h3>
                <p>
                  See fastest, cheapest, fewest-changes and comfortable routes, with every
                  leg, duration, fare and change in view.
                </p>
              </li>
              <li>
                <span className="home-step-marker" aria-hidden="true">
                  3
                </span>
                <h3>Take the plan with you</h3>
                <p>
                  Copy the full plan, read the confidence notes, and confirm live schedules
                  before you travel.
                </p>
              </li>
            </ol>
          </div>
        </section>

        <section className="home-local" id="local" aria-labelledby="local-title">
          <div className="home-container home-local-grid">
            <div className="home-local-copy">
              <p className="home-section-label">Local by design</p>
              <h2 id="local-title">Your questions aren’t someone else’s training data.</h2>
              <p>
                Planever.ai runs quietly on your own machine — no account, no API keys, no
                hidden cloud calls.
              </p>
              <dl className="home-local-facts">
                <div>
                  <dt>On this machine</dt>
                  <dd>
                    The tutor’s model loads locally and generates answers on-device.
                  </dd>
                </div>
                <div>
                  <dt>In this browser</dt>
                  <dd>
                    Chats, theme and history stay in localStorage. Delete any chat from the
                    sidebar.
                  </dd>
                </div>
                <div>
                  <dt>Out in the open</dt>
                  <dd>
                    Fares and timings are indicative, with confidence labels and
                    confirmation notes. Search is optional and extractive.
                  </dd>
                </div>
              </dl>
            </div>

            <div className="home-local-aside">
              <p className="home-local-poster">
                No cloud.
                <br />
                No account.
                <br />
                <em>No noise.</em>
              </p>
              <div className={`home-local-status ${health ? "is-online" : "is-offline"}`}>
                <CpuIcon />
                <div>
                  <strong>{health ? "Local model ready" : "Local model offline"}</strong>
                  <span>
                    {health
                      ? `${modelLabel} · running on this machine`
                      : "Start the local server to chat and plan."}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="home-final" aria-labelledby="final-title">
          <div className="home-container home-final-inner">
            <div>
              <p className="home-section-label">Ready when you are</p>
              <h2 id="final-title">Where are you headed?</h2>
              <p>Start with a route — or bring a question.</p>
            </div>
            <div className="home-final-actions">
              <a className="home-cta" href="#/planner">
                Plan my route
              </a>
              <a className="home-cta home-cta-ghost" href="#/chat">
                Ask the tutor
              </a>
            </div>
          </div>
        </section>
      </main>

      <footer className="home-footer">
        <div className="home-container">
          <div className="home-footer-top">
            <div className="home-footer-brand">
              <a className="home-brand" href="#top" aria-label="Planever.ai home">
                <span className="brand-mark" aria-hidden="true">
                  <BrandMark />
                </span>
                <span className="home-brand-name">Planever.ai</span>
              </a>
              <p>A local-first workspace for Indian travel and computer science.</p>
            </div>
            <nav className="home-footer-nav" aria-label="Footer">
              <div>
                <span>Tools</span>
                <a href="#route-planner">Route planner</a>
                <a href="#ai-tutor">AI tutor</a>
              </div>
              <div>
                <span>Explore</span>
                <a href="#how-it-works">How it works</a>
                <a href="#local">Local by design</a>
              </div>
            </nav>
          </div>
          <div className="home-footer-bottom">
            <p>
              © {year} Planever.ai. Fares and timings are indicative — confirm live
              schedules before travelling. Web results, when enabled, come from Wikipedia
              and Tavily.
            </p>
            <a href="#top">Back to top</a>
          </div>
        </div>
      </footer>
    </div>
  );
}
