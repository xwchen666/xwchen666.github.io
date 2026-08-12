import gptArchitecture from "@/content/blog/llm-foundations/01-gpt-network-architecture/article.md?raw";
import postTraining from "@/content/blog/llm-foundations/02-post-training/article.md?raw";
import mlFoundations from "@/content/blog/ml-engineering/01-foundations/article.md?raw";

export type Article = {
  slug: string;
  seriesSlug: "llm-foundations" | "ml-engineering";
  series: string;
  order: number;
  title: string;
  eyebrow: string;
  description: string;
  readingTime: string;
  updated: string;
  accent: "violet" | "lime" | "cyan";
  markdown: string;
  assetBase: string;
  slidesUrl: string;
};

export const articles: Article[] = [
  {
    slug: "gpt-network-architecture",
    seriesSlug: "llm-foundations",
    series: "Large Language Model Foundations",
    order: 1,
    title: "GPT Architecture",
    eyebrow: "From tokens to logits",
    description:
      "A layer-by-layer tour of GPT-2, from attention and forward propagation to training, inference, and modern open-model architectures.",
    readingTime: "38 min read",
    updated: "2026.08",
    accent: "violet",
    markdown: gptArchitecture,
    assetBase: "/assets/articles/gpt-network-architecture",
    slidesUrl: "/slides/llm-foundations/gpt-network-architecture/index.html",
  },
  {
    slug: "post-training",
    seriesSlug: "llm-foundations",
    series: "Large Language Model Foundations",
    order: 2,
    title: "Post-Training Algorithms",
    eyebrow: "From SFT and RL to OPD",
    description: "introduction to sft, rl, and OPD",
    readingTime: "55 min read",
    updated: "2026.08",
    accent: "lime",
    markdown: postTraining,
    assetBase: "/assets/articles/post-training",
    slidesUrl: "/slides/llm-foundations/post-training/index.html",
  },
  {
    slug: "ml-foundations",
    seriesSlug: "ml-engineering",
    series: "Machine Learning Engineering Foundations",
    order: 1,
    title: "Machine Learning Foundations",
    eyebrow: "From MLPs to backpropagation",
    description:
      "Build an engineering intuition for parameter counts, FLOPs, gradient descent, backpropagation, and optimizers, starting from a simple MLP.",
    readingTime: "24 min read",
    updated: "2026.08",
    accent: "cyan",
    markdown: mlFoundations,
    assetBase: "/assets/articles/ml-foundations",
    slidesUrl: "/slides/ml-engineering/ml-foundations/index.html",
  },
];

export const series = [
  {
    slug: "llm-foundations",
    index: "01",
    title: "Large Language Model Foundations",
    description: "A structured path from model architecture to post-training and modern language-model systems.",
    count: 2,
    accent: "violet",
  },
  {
    slug: "ml-engineering",
    index: "02",
    title: "Machine Learning Engineering Foundations",
    description: "Understand the engineering systems behind model training, from tensors and memory to computation.",
    count: 1,
    accent: "cyan",
  },
] as const;

export function articleHref(article: Article) {
  return `/blog/${article.seriesSlug}/${article.slug}`;
}

export function getArticle(seriesSlug: string, slug: string) {
  return articles.find(
    (article) => article.seriesSlug === seriesSlug && article.slug === slug,
  );
}
