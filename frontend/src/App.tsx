import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Menu, X } from "lucide-react";
import { api, type AIProviderId } from "./api/client";
import { AIProviderModal } from "./components/AIProviderModal";
import { CapabilitiesModal } from "./components/CapabilitiesModal";
import { CreateJobComposer } from "./components/CreateJobComposer";
import { JobWorkspace } from "./components/JobWorkspace";
import { Sidebar } from "./components/Sidebar";

export function App() {
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [newJobDrawerOpen, setNewJobDrawerOpen] = useState(false);
  const [capsModalOpen, setCapsModalOpen] = useState(false);
  const [aiModalProvider, setAiModalProvider] = useState<AIProviderId | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [autoSelectedInitial, setAutoSelectedInitial] = useState(false);

  const capsQuery = useQuery({
    queryKey: ["capabilities"],
    queryFn: api.getCapabilities,
  });

  const jobsQuery = useQuery({
    queryKey: ["jobs"],
    queryFn: api.listJobs,
    refetchInterval: 4000,
  });

  const jobs = jobsQuery.data ?? [];

  // Auto-open the most recent job if user already has jobs (or stay on composer if empty)
  useEffect(() => {
    if (!autoSelectedInitial && jobsQuery.isSuccess) {
      setAutoSelectedInitial(true);
      if (jobs[0] && !selectedJobId) {
        setSelectedJobId(jobs[0].job_id);
      }
    }
  }, [autoSelectedInitial, jobsQuery.isSuccess, jobs, selectedJobId]);

  const handleOpenNewJob = () => {
    if (selectedJobId) {
      setNewJobDrawerOpen(true);
    } else {
      setSelectedJobId(null);
    }
  };

  const handleJobCreated = (jobId: string) => {
    setNewJobDrawerOpen(false);
    setSelectedJobId(jobId);
  };

  return (
    <div
      className="flex h-screen overflow-hidden"
      style={{ backgroundColor: "var(--bg-app)", color: "var(--text-primary)" }}
    >
      {/* Mobile Sidebar Trigger (only visible on small screens) */}
      <button
        type="button"
        onClick={() => setMobileSidebarOpen(true)}
        className="fixed top-3 left-3 z-30 flex h-9 w-9 items-center justify-center rounded-xl border bg-[var(--bg-surface)] text-[var(--text-secondary)] shadow-sm hover:bg-[var(--bg-hover)] lg:hidden"
        aria-label="打开任务栏"
      >
        <Menu className="h-4 w-4" />
      </button>

      {/* Main Master-Detail Studio Shell */}
      <Sidebar
        jobs={jobs}
        selectedJobId={selectedJobId}
        onSelectJob={(id) => {
          setSelectedJobId(id);
          setNewJobDrawerOpen(false);
        }}
        onOpenNewJob={handleOpenNewJob}
        onOpenCapabilities={() => setCapsModalOpen(true)}
        onOpenAiConfig={(provider = "gemini") => setAiModalProvider(provider)}
        capabilities={capsQuery.data}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <main className="studio-canvas flex-1 overflow-y-auto px-4 py-6 sm:px-6 lg:px-8">
        {selectedJobId ? (
          <div className="mx-auto w-full max-w-[1440px]">
            <JobWorkspace jobId={selectedJobId} />
          </div>
        ) : (
          <div className="mx-auto flex min-h-full w-full max-w-[1360px] items-center justify-center">
            <div className="w-full">
              <CreateJobComposer
                capabilities={capsQuery.data}
                onJobCreated={handleJobCreated}
                onOpenAiConfig={(provider = "gemini") => setAiModalProvider(provider)}
              />
            </div>
          </div>
        )}
      </main>

      {/* Slide-Over New Job Drawer (Create without leaving current job!) */}
      {newJobDrawerOpen && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-xs"
            onClick={() => setNewJobDrawerOpen(false)}
          />
          <div
            className="relative z-10 flex h-full w-full max-w-xl flex-col border-l"
            style={{
              backgroundColor: "var(--bg-app)",
              boxShadow: "var(--shadow-popover)",
            }}
          >
            <div
              className="flex items-center justify-between border-b px-5 py-3.5"
              style={{ backgroundColor: "var(--bg-surface)" }}
            >
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">新建任务</h2>
              <button
                type="button"
                onClick={() => setNewJobDrawerOpen(false)}
                className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-5">
              <CreateJobComposer
                capabilities={capsQuery.data}
                onJobCreated={handleJobCreated}
                onOpenAiConfig={(provider = "gemini") => setAiModalProvider(provider)}
                compact
              />
            </div>
          </div>
        </div>
      )}

      {/* Engine Capabilities Modal */}
      <CapabilitiesModal
        open={capsModalOpen}
        onClose={() => setCapsModalOpen(false)}
        capabilities={capsQuery.data}
        onOpenAiConfig={(provider = "gemini") => {
          setCapsModalOpen(false);
          setAiModalProvider(provider);
        }}
      />

      {/* AI Provider Configuration & Smoke Test Modal */}
      <AIProviderModal
        open={aiModalProvider !== null}
        initialProvider={aiModalProvider ?? "gemini"}
        onClose={() => setAiModalProvider(null)}
      />
    </div>
  );
}

export default App;
