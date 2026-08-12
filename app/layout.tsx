import type { Metadata } from "next";
import { MathJaxClient } from "@/app/components/MathJaxClient";
import { SiteFooter } from "@/app/components/SiteFooter";
import { SiteHeader } from "@/app/components/SiteHeader";
import "./globals.css";

export const metadata: Metadata = {
  title: "Xiaowei · ML Systems & Large Models",
  description: "A personal site about large models, machine-learning engineering, and systems practice.",
  openGraph: {
    title: "Xiaowei · ML Systems & Large Models",
    description: "Making complex models clear.",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "Xiaowei · ML Systems & Large Models",
    description: "Making complex models clear.",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <SiteHeader />
        {children}
        <SiteFooter />
        <MathJaxClient />
      </body>
    </html>
  );
}
