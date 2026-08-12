import Link from "next/link";
import { ArticleCard } from "@/app/components/ArticleCard";
import { articles, series } from "@/app/data/articles";

export default function Home() {
  return (
    <main>
      <section className="home-hero">
        <div className="shell hero-grid">
          <div className="hero-copy">
            <div className="availability">
              <span />
              ML Systems · Large Models · Engineering Notes
            </div>
            <h1>
              Making complex models
              <em> clear.</em>
            </h1>
            <p className="hero-lede">
              I work on large-model training and machine-learning systems, turning architecture, algorithms, and engineering practice into durable essays and slides.
            </p>
            <div className="hero-actions">
              <Link className="button button-primary" href="/blog">
                Start reading <span>↗</span>
              </Link>
              <Link className="button button-secondary" href="/projects">
                Explore projects
              </Link>
            </div>
          </div>
          <div className="hero-visual" aria-label="Current areas of focus">
            <div className="visual-label">CURRENT FOCUS</div>
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="model-core">
              <span>LLM</span>
              <strong>Systems</strong>
            </div>
            <div className="visual-note note-one">Post-Training</div>
            <div className="visual-note note-two">Architecture</div>
            <div className="visual-note note-three">Engineering</div>
          </div>
        </div>
      </section>

      <section className="section shell">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Writing / Series</p>
            <h2>From concepts to systems, one layer at a time</h2>
          </div>
          <Link href="/blog">All writing →</Link>
        </div>
        <div className="series-grid">
          {series.map((item) => (
            <article key={item.slug} className={`series-card accent-${item.accent}`}>
              <div className="series-number">{item.index}</div>
              <div>
                <p className="series-count">{item.count} published</p>
                <h3>{item.title}</h3>
                <p>{item.description}</p>
              </div>
              <Link href={`/blog#${item.slug}`} aria-label={`View ${item.title}`}>
                ↗
              </Link>
            </article>
          ))}
        </div>
      </section>

      <section className="section section-ink">
        <div className="shell">
          <div className="section-heading section-heading-light">
            <div>
              <p className="eyebrow">Selected articles</p>
              <h2>Reviewed and published</h2>
            </div>
            <span className="edition">EDITION 01 · 2026</span>
          </div>
          <div className="article-grid">
            {articles.map((article) => (
              <ArticleCard key={article.slug} article={article} />
            ))}
          </div>
        </div>
      </section>

      <section className="section shell about-grid">
        <div>
          <p className="eyebrow">About</p>
          <h2>Research, engineering, and explanation</h2>
        </div>
        <div className="about-copy">
          <p>
            This site is a record of how I understand large models and machine-learning engineering. Each topic pairs a long-form essay for complete reasoning with slides for a fast structural overview.
          </p>
          <div className="about-links">
            <Link href="/cv">CV →</Link>
            <Link href="/projects">Projects →</Link>
          </div>
        </div>
      </section>
    </main>
  );
}
