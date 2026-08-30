import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: false, // disable double-invoke for WS connections
};

export default nextConfig;
