import { ArticleCard } from "@/app/components/ArticleCard";
import { articles, series } from "@/app/data/articles";

export const metadata = {
  title: "Blog · Xiaowei",
  description: "Writing on large language models and machine-learning engineering.",
};

export default function BlogPage() {
  return (
    <main>
      <div className="shell series-list">
        {series.map((item) => {
          const seriesArticles = articles.filter((article) => article.seriesSlug === item.slug);
          return (
            <section id={item.slug} className="series-section" key={item.slug}>
              <div className="series-section-head">
                <span>{item.index}</span>
                <div>
                  <h2>{item.title}</h2>
                </div>
                <b>{seriesArticles.length} ARTICLES</b>
              </div>
              <div className="article-grid article-grid-light">
                {seriesArticles.map((article) => (
                  <ArticleCard key={article.slug} article={article} />
                ))}
              </div>
            </section>
          );
        })}
      </div>
    </main>
  );
}
