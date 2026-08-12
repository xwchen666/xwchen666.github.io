export const metadata = {
  title: "CV · Xiaowei",
  description: "Xiaowei's experience and professional focus.",
};

export default function CvPage() {
  return (
    <main>
      <section className="page-hero page-hero-cv">
        <div className="shell page-hero-inner">
          <p className="eyebrow">Curriculum Vitae</p>
          <h1>CV</h1>
          <p>Professional experience will be published after review. For now, this page preserves the information structure without inventing unconfirmed details.</p>
        </div>
      </section>
      <section className="shell cv-layout">
        <aside>
          <div className="cv-monogram">XW</div>
          <h2>Xiaowei</h2>
          <p>Machine Learning · Large Models · Systems</p>
        </aside>
        <div className="cv-main">
          {["Experience", "Education", "Selected Work", "Skills"].map((label, index) => (
            <section className="cv-section" key={label}>
              <span>{String(index + 1).padStart(2, "0")}</span>
              <div>
                <h3>{label}</h3>
                <p>Reviewed details to be added</p>
              </div>
            </section>
          ))}
        </div>
      </section>
    </main>
  );
}
