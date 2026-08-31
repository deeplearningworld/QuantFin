import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "HFT OFI Predictor",
  description: "Real-time order flow imbalance dashboard",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body suppressHydrationWarning>{children}</body>
    </html>
  );
}
