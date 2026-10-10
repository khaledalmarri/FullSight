import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: {
    // The dev-tools badge defaults to the bottom-left, directly on top of the
    // sidebar's sign-out control. Dev-only, but it makes the control
    // unclickable while developing.
    position: "bottom-right",
  },
};

export default nextConfig;
