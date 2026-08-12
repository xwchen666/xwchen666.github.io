import { ArticlePage } from "@/app/components/ArticlePage";
import { getArticle } from "@/app/data/articles";

const article = getArticle("ml-engineering", "ml-foundations")!;

export const metadata = {
  title: `${article.title} · Xiaowei`,
  description: article.description,
};

export default function Page() {
  return <ArticlePage article={article} />;
}

