import type { Metadata, Viewport } from "next";
import SiteHeader from "./components/SiteHeader";
import "./globals.css";

export const metadata: Metadata = {
  title: "Dual-Model Pure No-Prior: Predizioni Serie A ed Eredivisie",
  description:
    "Architettura Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) con benchmark RPS Bet365 e Consensus Kelly v2.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#0c0d0e",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="it">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>
        <SiteHeader />
        <div id="main-content" className="app-canvas">
          {children}
        </div>
        <footer className="app-footer">
          <span>Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) · Consensus Kelly v2</span>
          <span>Dati storici football-data.co.uk e Transfermarkt · Stime statistiche, non consigli di scommessa.</span>
        </footer>
      </body>
    </html>
  );
}
