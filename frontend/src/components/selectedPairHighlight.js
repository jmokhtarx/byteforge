/**
 * Return indices participating in left-to-right, non-overlapping pair matches.
 *
 * @param {readonly number[]} tokenIds
 * @param {readonly [number, number]} pair
 * @returns {Set<number>}
 */
export function getNonOverlappingPairTokenIndices(tokenIds, pair) {
  const highlightedIndices = new Set();
  let index = 0;

  while (index < tokenIds.length - 1) {
    if (tokenIds[index] === pair[0] && tokenIds[index + 1] === pair[1]) {
      highlightedIndices.add(index);
      highlightedIndices.add(index + 1);
      index += 2;
    } else {
      index += 1;
    }
  }

  return highlightedIndices;
}
