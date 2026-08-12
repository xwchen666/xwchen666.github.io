import Link from "next/link";
import { articleHref, type Article } from "@/app/data/articles";

export function ArticleCard({ article }: { article: Article }) {
  return (
    <article className={`article-card accent-${article.accent}`}>
      <div className="article-card-meta">
        <span>{String(article.order).padStart(2, "0")}</span>
        <span>{article.readingTime}</span>
      </div>
      <p className="eyebrow">{article.eyebrow}</p>
      <h3>
        <Link href={articleHref(article)}>{article.title}</Link>
      </h3>
      <p>{article.description}</p>
      <div className="card-actions">
        <Link href={articleHref(article)}>Read more →</Link>
        <a href={article.slidesUrl}>Slides ↗</a>
      </div>
    </article>
  );
}
