// The CDN build uses a revision-pinned, fixed-shape public export. Other builds use the bundled dynamic graph.
export const remoteModel = import.meta.env.VITE_MODEL_URL as string | undefined;
export const fixedSize = remoteModel ? 640 : undefined;
export const modelDigest = import.meta.env.VITE_MODEL_SHA256 as
  | string
  | undefined;
