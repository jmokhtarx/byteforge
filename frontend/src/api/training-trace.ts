export interface TrainingTraceSummary {
  initial_vocab_size: number;
  actual_vocab_size: number;
  target_vocab_size: number;
  min_frequency: number;
  merge_count: number;
  stopping_reason: string;
  training_texts: string[];
  initial_sequences: number[][];
}

export interface PairFrequency {
  left_id: number;
  right_id: number;
  frequency: number;
}

export interface TrainingStep {
  step_index: number;
  merge_number: number;
  total_merges: number;
  pair_frequencies: PairFrequency[];
  selected_left_id: number;
  selected_right_id: number;
  pair_frequency: number;
  new_id: number;
  new_token_bytes: number[];
  sequences_before: number[][];
  sequences_after: number[][];
  changed_sequence_indices: number[];
}

export interface TokenLookup {
  token_id: number;
  display: string;
  raw_bytes: number[];
  is_base: boolean;
  merge_number: number | null;
  left_id: number | null;
  right_id: number | null;
  frequency: number | null;
}

export interface TokenSearchResponse {
  query: string;
  matches: TokenLookup[];
  ambiguous: boolean;
}

async function requestJson<T>(
  path: string,
  signal: AbortSignal,
  apiName = "Training trace API",
): Promise<T> {
  const response = await fetch(path, { signal });
  if (!response.ok) {
    throw new Error(`${apiName} returned HTTP ${response.status} for ${path}.`);
  }
  return (await response.json()) as T;
}

export function getTrainingTraceSummary(
  signal: AbortSignal,
): Promise<TrainingTraceSummary> {
  return requestJson<TrainingTraceSummary>("/api/training/trace", signal);
}

export function getTrainingStep(
  stepIndex: number,
  signal: AbortSignal,
): Promise<TrainingStep> {
  return requestJson<TrainingStep>(
    `/api/training/trace/steps/${stepIndex}`,
    signal,
  );
}

export function searchTrainingTokens(
  query: string,
  signal: AbortSignal,
): Promise<TokenSearchResponse> {
  return requestJson<TokenSearchResponse>(
    `/api/training/tokens/search?query=${encodeURIComponent(query)}`,
    signal,
    "Token search API",
  );
}
