import { ArticlePage } from "@/app/components/ArticlePage";
import { getArticle } from "@/app/data/articles";

const article = getArticle("llm-foundations", "post-training")!;

export const metadata = {
  title: `${article.title} · Xiaowei`,
  description: article.description,
};

export default function Page() {
  return <ArticlePage article={article} />;
}

