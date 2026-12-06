import type { Metadata } from "next";
import "./globals.css";
import { LanguageProvider } from "@/lib/i18n";
import { AuthProvider } from "@/lib/auth";
import { AuthGate } from "@/components/AuthGate";
import { AppShell } from "@/components/AppShell";
import { ToastProvider } from "@/components/Toast";
import { ThemeProvider, THEME_SCRIPT } from "@/lib/theme";

export const metadata: Metadata = {
  title: "Full Sight",
  description: "Multilingual meeting assistant for Emirati Arabic and English",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    // The theme class is set before hydration by THEME_SCRIPT, so the server's
    // <html> legitimately differs from the client's.
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="antialiased">
        <ThemeProvider>
          <LanguageProvider>
            <ToastProvider>
              <AuthProvider>
                <AuthGate>
                  <AppShell>{children}</AppShell>
                </AuthGate>
              </AuthProvider>
            </ToastProvider>
          </LanguageProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
