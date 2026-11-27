/** True when the page is opened with ?video, the mode the demo recorder drives. */
export const VIDEO = typeof window !== "undefined" && new URLSearchParams(window.location.search).has("video");
