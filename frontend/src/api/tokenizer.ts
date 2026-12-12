export interface TokenDetail {
  token_id: number;
  raw_bytes: number[];
  display: string;
  parents: TokenParentDetail[] | null;
}

export interface TokenParentDetail {
  token_id: number;
  display: string;
}

interface TokenizeResponse {
  tokens: TokenDetail[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function parseToken(value: unknown): TokenDetail {
  if (
    !isRecord(value) ||
    !Number.isInteger(value.token_id) ||
    typeof value.display !== "string" ||
    !Array.isArray(value.raw_bytes) ||
    !value.raw_bytes.every(
      (byte) => Number.isInteger(byte) && byte >= 0 && byte <= 255,
    )
  ) {
    throw new Error("The tokenizer API returned an invalid token detail.");
  }

  const parents = value.parents;
  if (
    parents !== undefined &&
    parents !== null &&
    (!Array.isArray(parents) ||
      parents.length !== 2 ||
      !parents.every(
        (parent) =>
          isRecord(parent) &&
          Number.isInteger(parent.token_id) &&
          typeof parent.display === "string",
      ))
  ) {
    throw new Error("The tokenizer API returned invalid token parent details.");
  }

  return {
    token_id: value.token_id as number,
    raw_bytes: value.raw_bytes as number[],
    display: value.display,
    parents: Array.isArray(parents)
      ? parents.map((parent) => ({
          token_id: (parent as Record<string, unknown>).token_id as number,
          display: (parent as Record<string, unknown>).display as string,
        }))
      : null,
  };
}

export async function tokenizeText(
  text: string,
  signal: AbortSignal,
): Promise<TokenizeResponse> {
  const response = await fetch("/api/tokenize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
    signal,
  });

  if (!response.ok) {
    throw new Error(`Tokenizer API returned HTTP ${response.status}.`);
  }

  const body: unknown = await response.json();
  if (!isRecord(body) || !Array.isArray(body.tokens)) {
    throw new Error("The tokenizer API response must contain a tokens array.");
  }

  const tokens = body.tokens.map(parseToken);
  const reconstructedBytes = tokens.flatMap((token) => token.raw_bytes);
  const inputBytes = Array.from(new TextEncoder().encode(text));
  if (
    reconstructedBytes.length !== inputBytes.length ||
    reconstructedBytes.some((byte, index) => byte !== inputBytes[index])
  ) {
    throw new Error("Returned token bytes do not match the submitted UTF-8 text.");
  }

  return { tokens };
}
