import Link from "next/link";
import { articles, articleHref, type Article } from "@/app/data/articles";
import { ArticleToc } from "./ArticleToc";
import { parseMarkdown } from "./MarkdownArticle";

export function ArticlePage({ article }: { article: Article }) {
  const { content, toc } = parseMarkdown(article.markdown, article.assetBase);
  const visibleToc = toc.filter((item) => item.level <= 3);
  const siblings = articles
    .filter((item) => item.seriesSlug === article.seriesSlug)
    .sort((a, b) => a.order - b.order);
  const currentIndex = siblings.findIndex((item) => item.slug === article.slug);
  const previous = siblings[currentIndex - 1];
  const next = siblings[currentIndex + 1];

  return (
    <main>
      <section className={`article-hero accent-${article.accent}`}>
        <div className="shell article-hero-inner">
          <div>
            <Link className="back-link" href="/blog">
              ← All writing
            </Link>
            <p className="eyebrow">
              {article.series} · {String(article.order).padStart(2, "0")}
            </p>
            <h1>{article.title}</h1>
            <p className="article-deck">{article.description}</p>
            <div className="article-byline">
              <span>{article.readingTime}</span>
              <span>Updated {article.updated}</span>
              <span className="reviewed-badge">Reviewed</span>
            </div>
          </div>
          <a className="slides-panel" href={article.slidesUrl}>
            <span>Another way to explore</span>
            <strong>Open slides</strong>
            <i>↗</i>
          </a>
        </div>
      </section>

      <div className="shell article-layout">
        <ArticleToc items={visibleToc} />
        <article className="prose">{content}</article>
      </div>

      <nav className="shell article-pagination" aria-label="Navigate this article series">
        {previous ? (
          <Link href={articleHref(previous)}>
            <span>Previous</span>
            <strong>{previous.title}</strong>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link className="next-link" href={articleHref(next)}>
            <span>Next</span>
            <strong>{next.title}</strong>
          </Link>
        )}
      </nav>
    </main>
  );
}
