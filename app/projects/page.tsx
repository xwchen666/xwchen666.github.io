export const metadata = {
  title: "Projects · Xiaowei",
  description: "Projects in machine-learning systems and large models.",
};

export default function ProjectsPage() {
  return (
    <main>
      <section className="page-hero page-hero-projects">
        <div className="shell page-hero-inner">
          <p className="eyebrow">Projects / Build log</p>
          <h1>Projects and practice</h1>
          <p>Each project will document its context, key decisions, system design, results, and lessons—not just a screenshot.</p>
        </div>
      </section>
      <section className="shell placeholder-section">
        <div className="placeholder-card">
          <span className="placeholder-index">01</span>
          <div>
            <p className="eyebrow">Coming next</p>
            <h2>Projects are being prepared</h2>
            <p>The first version establishes the project-page structure. Each project will be published as a dedicated page once its content is reviewed.</p>
          </div>
          <div className="placeholder-fields">
            <span>Context</span>
            <span>Architecture</span>
            <span>Decisions</span>
            <span>Results</span>
          </div>
        </div>
      </section>
    </main>
  );
}
