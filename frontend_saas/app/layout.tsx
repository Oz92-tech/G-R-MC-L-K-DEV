import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Retail Vision AI — Kurumsal Perakende & Kafe Analitik SaaS",
  description:
    "Mevcut CCTV kameralarla KVKK 6698 uyumlu bolge analitigi, Kafe Modu, YOLO-World urun tespiti ve POS CSV fuzyonu.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="tr" className="dark">
      <body>{children}</body>
    </html>
  );
}
