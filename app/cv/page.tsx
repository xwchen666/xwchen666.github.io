type Project = {
  title: string;
  summary: string;
  details?: { label: string; text: string }[];
  link?: { label: string; href: string };
};

type Role = {
  company: string;
  period: string;
  title: string;
  location: string;
  projects: Project[];
};

const experience: Role[] = [
  {
    company: "TikTok Inc.",
    period: "Jun 2024 — Present",
    title: "Senior Machine Learning Engineer",
    location: "San Jose, CA",
    projects: [
      {
        title: "Video Value Model for Resource Allocation",
        summary:
          "Led the end-to-end development of the video value model that prioritizes hot videos for next-generation transcoding (H.266/H.265) and prunes low share/download videos from real-time watermark storage—balancing user experience with lower CDN and storage costs.",
        details: [
          {
            label: "Modeling",
            text: "Designed a multi-task DNN with a shared bottom, task-specific heads, and large-scale sparse embeddings to replace GBDT, improving prediction accuracy by more than 10%.",
          },
          {
            label: "ML infrastructure",
            text: "Built configuration-driven feature and model services for online feature serving, training-data dumps, and inference—decoupling iteration from redeployment for faster, safer updates.",
          },
          {
            label: "Model quality",
            text: "Built end-to-end monitoring across feature quality, label quality, training metrics, and serving effectiveness, with automated release gates and model failover that prevented incidents previously wasting petabytes of bandwidth.",
          },
        ],
      },
      {
        title: "Content Understanding for Cross-Language Distribution",
        summary:
          "Built TikTok's cross-language content stack across 170+ countries: predicting the languages each user understands, identifying item language, and translating subtitles, descriptions, comments, and ads across feed, search, and monetization surfaces.",
        details: [
          {
            label: "User language prediction",
            text: "Designed a Qwen3-based system that infers comprehensible languages from 20+ behavioral signals, deployed at scale through distributed PySpark inference.",
          },
          {
            label: "Item language prediction",
            text: "Shipped a fastText baseline for rapid coverage, then advanced to a vision-language model trained on GPT-4o-labeled data that reasons jointly over titles, hashtags, OCR, and ASR text.",
          },
          {
            label: "Cross-language translation",
            text: "Evolved the engine from small NMT models to external LLMs and then a self-trained, fine-tuned LLM with contextual production data. EAGLE3, DFlash, FP8, and vLLM lifted throughput 2.1× and reduced external-LLM cost by about $22K per day.",
          },
        ],
      },
      {
        title: "ASR Quality and Serving Optimization",
        summary:
          "Drove ASR improvements across model quality and serving infrastructure for TikTok's subtitle, translation, and trust & safety pipelines.",
        details: [
          {
            label: "High-quality data",
            text: "Designed a multimodal-LLM pipeline that uses audio and video context to correct entity and semantic errors that audio-only models cannot resolve, outperforming the production baseline on human-labeled ground truth.",
          },
          {
            label: "Training infrastructure",
            text: "Built a unified framework supporting multiple ASR architectures, including Whisper and Qwen3-ASR, with SFT and RL pipelines.",
          },
          {
            label: "Inference optimization",
            text: "Decomposed Parakeet-TDT pipelines and captured CUDA Graphs for 5× throughput. Used TensorRT-LLM's Executor API to give Whisper continuous batching, reaching 10× QPS with 9× lower tail latency.",
          },
        ],
      },
    ],
  },
  {
    company: "ByteDance Inc.",
    period: "May 2020 — Jun 2024",
    title: "Senior Software Engineer, Tech Lead",
    location: "San Jose, CA",
    projects: [
      {
        title: "Monisight — Observability and Monitoring Platform for IT",
        summary:
          "Led a team of 15+ to launch the product from zero to one, competing in the enterprise observability market with Datadog, Dynatrace, and BigPanda.",
        details: [
          {
            label: "Data pipeline",
            text: "Designed a configurable collection → ETL → analytics pipeline that transforms raw telemetry into structured data and events.",
          },
          {
            label: "Alert lifecycle",
            text: "Built a UI for configuring the complete monitoring data → alert → incident → action workflow.",
          },
          {
            label: "Entity management",
            text: "Enabled configurable entity extraction across multiple sources and centralized management of their observability attributes.",
          },
          {
            label: "AI features",
            text: "Added anomaly-based alert generation and LLM + RAG incident summaries with remediation suggestions.",
          },
        ],
      },
      {
        title: "NetAIOps — Anomaly Detection for Online Network Traffic",
        summary:
          "Designed and implemented an anomaly-detection system for large-scale online network traffic using Hive, PySpark, and task orchestration.",
        details: [
          {
            label: "Bandwidth planning",
            text: "Combined Robust-STL, change-point detection, and weighted linear regression to predict traffic trends and flag lines likely to cross warning thresholds within two months.",
          },
          {
            label: "Real-time detection",
            text: "Implemented ARIMA as a Flink UDF to identify anomalous traffic patterns in real time.",
          },
        ],
      },
    ],
  },
  {
    company: "Baidu Research Institution",
    period: "Apr 2019 — May 2020",
    title: "Research Scientist",
    location: "Sunnyvale, CA",
    projects: [
      {
        title: "Detecting Adversarial Audios by Recursive Filter with Randomization",
        summary:
          "Proposed an adversarial-audio detection and defense system based on recursive filters, using randomization to further increase robustness.",
      },
      {
        title: "Perceptron Robustness Benchmark",
        summary:
          "Co-built a framework-agnostic robustness benchmark for computer-vision DNNs, supporting classification and object detection across PyTorch, TensorFlow, Keras, and cloud APIs.",
        link: {
          label: "View on GitHub",
          href: "https://github.com/baidu-advbox/perceptron-benchmark",
        },
      },
    ],
  },
];

const skills = [
  {
    label: "Machine Learning & AI",
    value:
      "Large-scale sparse DNNs, LLM fine-tuning (SFT/RL), multimodal LLMs, feature engineering, distributed training and serving",
  },
  {
    label: "LLM Inference & Systems",
    value:
      "vLLM, speculative decoding (EAGLE, DFlash), FP8 quantization, TensorRT-LLM, FlashAttention, CUDA Graph, DeepSpeed",
  },
  {
    label: "Distributed Systems",
    value:
      "Spark, Flink, Hive, ClickHouse, Elasticsearch, VictoriaMetrics, vector databases",
  },
  {
    label: "Infrastructure",
    value: "Scalable feature stores, real-time model serving, data-pipeline architecture",
  },
  {
    label: "Languages",
    value: "Python, C++, SQL",
  },
] as const;

const publications = [
  {
    venue: "TKDD '18",
    title: "Mining Graphlet Counts in Online Social Networks",
    authors: "Xiaowei Chen and John C.S. Lui",
    note: "Journal version of the ICDM '16 paper",
  },
  {
    venue: "ICML '21",
    title: "Multi-layered Network Exploration via Random Walks: From Offline Optimization to Online Learning",
    authors: "Xutong Liu, Xiaowei Chen, Wei Chen, and John C.S. Lui",
    note: "Oral",
  },
  {
    venue: "NeurIPS '18",
    title: "Community Exploration: From Offline Optimization to Online Learning",
    authors: "Xiaowei Chen, Weiran Huang, Wei Chen, and John C.S. Lui",
    note: "Acceptance rate: 20.8%",
  },
  {
    venue: "ASONAM '17",
    title: "A Unified Framework to Estimate Global and Local Graphlet Counts for Streaming Graphs",
    authors: "Xiaowei Chen and John C.S. Lui",
    note: "Best paper runner-up · Acceptance rate: 19%",
  },
  {
    venue: "PVLDB '17",
    title: "A General Framework for Estimating Graphlet Statistics via Random Walk",
    authors: "Xiaowei Chen, Yongkun Li, Pinghui Wang, and John C.S. Lui",
    note: "Acceptance rate: 17.7%",
  },
  {
    venue: "ICDM '16",
    title: "Mining Graphlet Counts in Online Social Networks",
    authors: "Xiaowei Chen and John C.S. Lui",
    note: "Best paper candidate · Acceptance rate: 8.5%",
  },
  {
    venue: "ASONAM '15",
    title: "I/O Efficient Algorithms for Exact Distance Queries on Disk-Resident Dynamic Graphs",
    authors: "Yishi Lin, Xiaowei Chen, and John C.S. Lui",
    note: "Acceptance rate: 18%",
  },
] as const;

const sectionLinks = [
  ["01", "Experience", "experience"],
  ["02", "Education", "education"],
  ["03", "Skills", "skills"],
  ["04", "Publications", "publications"],
] as const;

export const metadata = {
  title: "CV · Xiaowei Chen",
  description:
    "Xiaowei Chen is a senior machine-learning engineer specializing in large models, inference systems, distributed ML, and production AI infrastructure.",
};

export default function CvPage() {
  return (
    <main className="cv-page">
      <section className="cv-hero">
        <div className="shell cv-hero-grid">
          <div className="cv-hero-copy">
            <p className="eyebrow">Curriculum Vitae / 2026</p>
            <h1>
              Xiaowei <em>Chen.</em>
            </h1>
            <p className="cv-intro">
              Senior machine-learning engineer building production AI systems across large-model inference, content understanding, speech, and distributed infrastructure.
            </p>
            <div className="cv-contact-row">
              <a href="mailto:veralchen@gmail.com">Email ↗</a>
              <a
                href="https://scholar.google.com/citations?user=skRvzjoAAAAJ&hl=en"
                target="_blank"
                rel="noreferrer"
              >
                Google Scholar ↗
              </a>
              <span>San Jose, CA</span>
            </div>
          </div>
        </div>
      </section>

      <div className="shell cv-content-grid">
        <aside className="cv-rail">
          <div className="cv-identity">
            <span className="cv-identity-mark">XW</span>
            <div>
              <strong>Ph.D., Computer Science</strong>
              <span>ML · LLMs · Systems</span>
            </div>
          </div>
          <nav aria-label="CV sections">
            <p>On this page</p>
            {sectionLinks.map(([index, label, href]) => (
              <a href={`#${href}`} key={href}>
                <span>{index}</span>
                {label}
              </a>
            ))}
          </nav>
        </aside>

        <div className="cv-body">
          <section className="cv-chapter" id="experience">
            <header className="cv-chapter-head">
              <span>01</span>
              <div>
                <p className="eyebrow">Career</p>
                <h2>Experience</h2>
              </div>
            </header>

            <div className="cv-experience-list">
              {experience.map((role) => (
                <article className="cv-role" key={role.company}>
                  <header>
                    <div>
                      <h3>{role.company}</h3>
                      <p>{role.title}</p>
                    </div>
                    <div className="cv-role-meta">
                      <span>{role.period}</span>
                      <span>{role.location}</span>
                    </div>
                  </header>

                  <div className="cv-project-list">
                    {role.projects.map((project) => (
                      <section className="cv-project" key={project.title}>
                        <div className="cv-project-title">
                          <h4>{project.title}</h4>
                          {project.link ? (
                            <a href={project.link.href} target="_blank" rel="noreferrer">
                              {project.link.label} ↗
                            </a>
                          ) : null}
                        </div>
                        <p>{project.summary}</p>
                        {project.details ? (
                          <ul>
                            {project.details.map((detail) => (
                              <li key={detail.label}>
                                <strong>{detail.label}</strong>
                                <span>{detail.text}</span>
                              </li>
                            ))}
                          </ul>
                        ) : null}
                      </section>
                    ))}
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section className="cv-chapter" id="education">
            <header className="cv-chapter-head">
              <span>02</span>
              <div>
                <p className="eyebrow">Academic foundation</p>
                <h2>Education</h2>
              </div>
            </header>

            <div className="cv-education-grid">
              <article>
                <div className="cv-education-topline">
                  <span>2014 — 2018</span>
                  <span>Hong Kong</span>
                </div>
                <h3>The Chinese University of Hong Kong</h3>
                <p className="cv-degree">Ph.D., Computer Science and Engineering</p>
                <ul>
                  <li>
                    Advisor: <a href="http://www.cse.cuhk.edu.hk/~cslui/">Prof. John C.S. Lui ↗</a>
                  </li>
                  <li>Research: large-scale graph analysis, social networks, sampling algorithms, and multi-armed bandits</li>
                  <li>Thesis: Online Social Network Analysis: Graphlet Counting and Community Exploration</li>
                  <li>Hong Kong PhD Fellowship</li>
                </ul>
              </article>

              <article>
                <div className="cv-education-topline">
                  <span>2010 — 2014</span>
                  <span>China</span>
                </div>
                <h3>Nanjing University</h3>
                <p className="cv-degree">B.S., Electronic Science and Engineering</p>
                <ul>
                  <li>GPA: 4.6 / 5.0</li>
                  <li>Outstanding Undergraduate</li>
                </ul>
              </article>
            </div>
          </section>

          <section className="cv-chapter" id="skills">
            <header className="cv-chapter-head">
              <span>03</span>
              <div>
                <p className="eyebrow">Toolkit</p>
                <h2>Skills</h2>
              </div>
            </header>

            <div className="cv-skills-list">
              {skills.map((skill, index) => (
                <div key={skill.label}>
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  <h3>{skill.label}</h3>
                  <p>{skill.value}</p>
                </div>
              ))}
            </div>
          </section>

          <section className="cv-chapter cv-publications" id="publications">
            <header className="cv-chapter-head">
              <span>04</span>
              <div>
                <p className="eyebrow">Research record</p>
                <h2>Publications</h2>
              </div>
              <a
                href="https://scholar.google.com/citations?user=skRvzjoAAAAJ&hl=en"
                target="_blank"
                rel="noreferrer"
              >
                Google Scholar ↗
              </a>
            </header>

            <ol className="cv-publication-list">
              {publications.map((publication) => (
                <li key={`${publication.venue}-${publication.title}`}>
                  <span className="cv-venue">{publication.venue}</span>
                  <div>
                    <h3>{publication.title}</h3>
                    <p>{publication.authors}</p>
                    <small>{publication.note}</small>
                  </div>
                </li>
              ))}
            </ol>
          </section>
        </div>
      </div>

      <section className="cv-outro">
        <div className="shell">
          <p className="eyebrow">Let&apos;s connect</p>
          <h2>Research depth.<br />Production scale.</h2>
          <a href="mailto:veralchen@gmail.com">veralchen@gmail.com ↗</a>
        </div>
      </section>
    </main>
  );
}
