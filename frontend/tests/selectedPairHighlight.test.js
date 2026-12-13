import assert from "node:assert/strict";
import test from "node:test";

import { getNonOverlappingPairTokenIndices } from "../src/components/selectedPairHighlight.js";

test("highlights both tokens for one adjacent pair", () => {
  assert.deepEqual(
    [...getNonOverlappingPairTokenIndices([4, 7, 9], [4, 7])],
    [0, 1],
  );
});

test("highlights multiple non-overlapping pair occurrences", () => {
  assert.deepEqual(
    [...getNonOverlappingPairTokenIndices([4, 7, 4, 7, 9], [4, 7])],
    [0, 1, 2, 3],
  );
});

test("selects only the first occurrence when pair occurrences overlap", () => {
  assert.deepEqual(
    [...getNonOverlappingPairTokenIndices([5, 5, 5], [5, 5])],
    [0, 1],
  );
});

test("does not highlight unrelated tokens between pair values", () => {
  assert.deepEqual(
    [...getNonOverlappingPairTokenIndices([4, 8, 7], [4, 7])],
    [],
  );
});

test("returns no highlighted indices when the pair is absent", () => {
  assert.deepEqual(
    [...getNonOverlappingPairTokenIndices([1, 2, 3], [4, 5])],
    [],
  );
});
