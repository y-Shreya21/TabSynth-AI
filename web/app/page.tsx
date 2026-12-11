import { Suspense } from "react";
import Link from "next/link";
import styles from "./page.module.css";

type Health = {
  status: string;
};

type Dataset = {
  id: string;
  name: string;
  num_rows: number;
  num_columns: number;
  target_column?: string | null;
  created_at?: string | null;
};

type Model = {
  id: string;
  name: string;
  created_at?: string | null;
};

type Job = {
  job_id: string;
  job_type: string;
  status: string;
  progress: number;
  created_at?: string | null;
};

type ApiResult<T> =
  | { data: T; error?: never }
  | { data?: never; error: string };

async function fetchApi<T>(path: string, requiresKey = true): Promise<T> {
  const baseUrl = process.env.TABSYNTH_API_URL?.replace(/\/+$/, "");
  const apiKey = process.env.TABSYNTH_API_KEY;
  if (!baseUrl) {
    throw new Error("Set TABSYNTH_API_URL in the Vercel project settings.");
  }
  if (requiresKey && !apiKey) {
    throw new Error("Set TABSYNTH_API_KEY in the Vercel project settings.");
  }

  const response = await fetch(`${baseUrl}${path}`, {
    cache: "no-store",
    headers: apiKey ? { "X-API-Key": apiKey } : undefined,
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    throw new Error(`API request failed (${response.status} ${response.statusText}).`);
  }
  return (await response.json()) as T;
}

async function load<T>(
  path: string,
  label: string,
  requiresKey = true,
): Promise<ApiResult<T>> {
  try {
    return { data: await fetchApi<T>(path, requiresKey) };
  } catch (error) {
    console.error(`Unable to load ${label.toLowerCase()}.`, error);
    return {
      error: `${label} could not be loaded.`,
    };
  }
}

function formatDate(value?: string | null): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "—"
    : new Intl.DateTimeFormat("en", {
        dateStyle: "medium",
        timeStyle: "short",
      }).format(date);
}

function statusStyle(status: string): string {
  switch (status.toLowerCase()) {
    case "completed":
      return styles.completed;
    case "failed":
      return styles.failed;
    case "running":
      return styles.running;
    case "queued":
      return styles.queued;
    default:
      return "";
  }
}

function displayStatus(status: string): string {
  switch (status.toLowerCase()) {
    case "completed":
      return "Completed";
    case "failed":
      return "Needs attention";
    case "running":
      return "In progress";
    case "queued":
      return "Queued";
    case "cancelled":
      return "Cancelled";
    default:
      return status.replaceAll("_", " ");
  }
}

function displayJobType(jobType: string): string {
  switch (jobType.toLowerCase()) {
    case "training":
      return "Model training";
    case "generation":
      return "Synthetic data generation";
    case "evaluation":
      return "Data evaluation";
    default:
      return jobType.replaceAll("_", " ");
  }
}

function DashboardLoading() {
  return (
    <div className={styles.loading} role="status">
      Loading overview…
    </div>
  );
}

async function OverviewData() {
  const [healthResult, datasetsResult, modelsResult, jobsResult] =
    await Promise.all([
      load<Health>("/health", "Workspace status", false),
      load<{ datasets: Dataset[] }>("/api/v1/datasets", "Datasets"),
      load<{ models: Model[] }>("/api/v1/models", "Models"),
      load<{ jobs: Job[] }>("/api/v1/jobs?limit=8", "Recent activity"),
    ]);

  const datasets = datasetsResult.data?.datasets ?? [];
  const models = modelsResult.data?.models ?? [];
  const jobs = jobsResult.data?.jobs ?? [];
  const completedJobs = jobs.filter((job) => job.status === "completed").length;
  const successRate = jobs.length
    ? Math.round((completedJobs / jobs.length) * 100)
    : 0;
  const health = healthResult.data;
  const errors = [
    healthResult.error,
    datasetsResult.error,
    modelsResult.error,
    jobsResult.error,
  ].filter((error): error is string => Boolean(error));

  return (
    <>
      {errors.length > 0 && (
        <div className={styles.alert} role="alert">
          <strong>Some workspace information is temporarily unavailable.</strong>
          <ul>
            {errors.map((error) => (
              <li key={error}>{error}</li>
            ))}
          </ul>
          <span>Refresh the page. If the issue continues, contact your administrator.</span>
        </div>
      )}

      <section className={styles.metrics} aria-label="Platform metrics">
        <article className={styles.metric}>
          <span className={styles.metricLabel}>Registered datasets</span>
          <strong>{datasetsResult.error ? "—" : datasets.length}</strong>
          <span className={styles.metricHint}>Available for training and evaluation</span>
        </article>
        <article className={styles.metric}>
          <span className={styles.metricLabel}>Trained models</span>
          <strong>{modelsResult.error ? "—" : models.length}</strong>
          <span className={styles.metricHint}>Ready for synthetic data generation</span>
        </article>
        <article className={styles.metric}>
          <span className={styles.metricLabel}>Recent jobs</span>
          <strong>{jobsResult.error ? "—" : jobs.length}</strong>
          <span className={styles.metricHint}>Recent training and generation activity</span>
        </article>
        <article className={styles.metric}>
          <span className={styles.metricLabel}>Recent success rate</span>
          <strong>{jobsResult.error || jobs.length === 0 ? "—" : `${successRate}%`}</strong>
          <span className={styles.metricHint}>
            {jobs.length ? `${completedJobs} of ${jobs.length} recent jobs completed` : "No recent jobs"}
          </span>
        </article>
      </section>

      <section className={styles.panel} aria-labelledby="datasets-title">
        <div className={styles.panelHeading}>
          <div>
            <p className={styles.eyebrow}>Your data</p>
            <h2 id="datasets-title">Datasets</h2>
          </div>
          <span className={styles.count}>{datasets.length} total</span>
        </div>
        {datasets.length === 0 && !datasetsResult.error ? (
          <p className={styles.empty}>No datasets have been registered yet.</p>
        ) : (
          <div className={styles.tableWrap}>
            <table>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Rows</th>
                  <th scope="col">Columns</th>
                  <th scope="col">Outcome</th>
                  <th scope="col">Added</th>
                </tr>
              </thead>
              <tbody>
                {datasets.slice(0, 6).map((dataset) => (
                  <tr key={dataset.id}>
                    <td>
                      <span className={styles.primaryCell}>{dataset.name}</span>
                    </td>
                    <td>{dataset.num_rows.toLocaleString()}</td>
                    <td>{dataset.num_columns}</td>
                    <td>{dataset.target_column || "—"}</td>
                    <td>{formatDate(dataset.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <div className={styles.lowerGrid}>
        <section className={styles.panel} aria-labelledby="models-title">
          <div className={styles.panelHeading}>
            <div>
              <p className={styles.eyebrow}>Your models</p>
              <h2 id="models-title">Recent models</h2>
            </div>
            <span className={styles.count}>{models.length} total</span>
          </div>
          {models.slice(0, 5).length === 0 && !modelsResult.error ? (
            <p className={styles.empty}>No trained models are available yet.</p>
          ) : (
            <ul className={styles.list}>
              {models.slice(0, 5).map((model) => (
                <li key={model.id} className={styles.listItem}>
                  <div>
                    <span className={styles.primaryCell}>{model.name}</span>
                  </div>
                  <time>{formatDate(model.created_at)}</time>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className={styles.panel} aria-labelledby="jobs-title">
          <div className={styles.panelHeading}>
            <div>
              <p className={styles.eyebrow}>Recent activity</p>
              <h2 id="jobs-title">Recent jobs</h2>
            </div>
          </div>
          {jobs.length === 0 && !jobsResult.error ? (
            <p className={styles.empty}>No background jobs have run yet.</p>
          ) : (
            <ul className={styles.list}>
              {jobs.map((job) => (
                <li key={job.job_id} className={styles.listItem}>
                  <div>
                    <span className={styles.primaryCell}>{displayJobType(job.job_type)}</span>
                  </div>
                  <span
                    className={`${styles.status} ${statusStyle(job.status)}`}
                  >
                    {displayStatus(job.status)}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>

      <footer className={styles.footer}>
        <span>
          Workspace{" "}
          <strong className={health?.status === "healthy" ? styles.online : ""}>
            {health?.status === "healthy" ? "Available" : "Status unavailable"}
          </strong>
        </span>
        <Link href="/" prefetch={false}>Refresh overview</Link>
      </footer>
    </>
  );
}

export default function Home() {
  return (
    <main className={styles.page}>
      <header className={styles.topbar}>
        <Link className={styles.brand} href="/" aria-label="TabSynth overview">
          <span className={styles.brandMark}>T</span>
          <span>TabSynth <span className={styles.brandMuted}>AI</span></span>
        </Link>
        <span className={styles.topbarLabel}>Synthetic data workspace</span>
      </header>

      <div className={styles.content}>
        <section className={styles.hero}>
          <div>
            <p className={styles.eyebrow}>Workspace</p>
            <h1>Overview</h1>
            <p className={styles.subtitle}>
              Review your datasets, trained models, and recent activity.
            </p>
          </div>
          <span className={styles.liveTag}>
            <span aria-hidden="true" />
            Live workspace data
          </span>
        </section>

        <Suspense fallback={<DashboardLoading />}>
          <OverviewData />
        </Suspense>
      </div>
    </main>
  );
}
