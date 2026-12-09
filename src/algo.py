import numpy as np
from itertools import combinations
from utils import purity


def find_concepts_random(ps, X_perturbations, rng=None, k=5, m=25):
    # k = set size, not counting the explained point
    # m = number of sets (consequently, number of concepts)

    if rng is None:
        rng = np.random.default_rng(seed=2026)

    concepts = []
    for _ in range(m):
        random_object_set = set(
            str(x) for x in rng.choice(X_perturbations.index, size=k, replace=True)
        )
        random_object_set.add(str(len(X_perturbations) - 1)) # This is the explained point
        intent = ps.intent(random_object_set)
        concepts.append((ps.extent(intent), intent))

    return concepts


def find_concepts_greedy_extend(ps, X_perturbations, rng=None, k=5, m=25, max_iterations=1000, max_n_candidate_x=10, verbose=True):
    # ps = Pattern Structure

    if rng is None:
        rng = np.random.default_rng(seed=2026)


    all_object_ids = set(X_perturbations.index.astype(str))
    explained_point_id = str(X_perturbations.index[-1])

    candidate_ids = [
        x for x in X_perturbations.index.astype(str)
        if x != explained_point_id
    ]

    concepts = []

    total_x_iterations = 0

    for i in range(m):

        # Sample k distinct points, excluding the explained point
        random_object_set = set(
            rng.choice(candidate_ids, size=k, replace=False)
        )
        random_object_set.add(explained_point_id)

        intent = ps.intent(random_object_set)
        current_concept = (ps.extent(intent), intent)

        current_purity = purity(
            X_perturbations,
            current_concept,
            X_perturbations.iloc[-1]["y_bb"]
        )

        while True:
            improved = False

            current_extent = set(current_concept[0])

            iteration_counter = max_n_candidate_x
            for x in all_object_ids - current_extent:
                if iteration_counter <= 0:
                    break
                else:
                    iteration_counter -= 1

                total_x_iterations += 1
                
                extended_set = current_extent | {x}

                intent = ps.intent(extended_set)
                new_concept = (ps.extent(intent), intent)

                new_purity = purity(
                    X_perturbations,
                    new_concept,
                    X_perturbations.iloc[-1]["y_bb"]
                )

                if new_purity > current_purity:
                    if verbose:
                        print(f"Set {i}: Improvement in purity of {new_purity - current_purity} achieved;")
                    random_object_set = set(new_concept[0])
                    current_concept = new_concept
                    current_purity = new_purity

                    improved = True
                    break

            if not improved:
                break

        concepts.append(current_concept)

    return concepts


def join(pattern_structure, concept_1, concept_2):
    common_description = concept_1[1] & concept_2[1]
    return (pattern_structure.extent(common_description), common_description)


def find_concepts_greedy_join(ps, X_perturbations, rng=None, k=5, m=25, max_iterations=1000, verbose=True):
    # ps = Pattern Structure
    if rng is None:
        rng = np.random.default_rng(seed=2026)

    explained_point_id = str(X_perturbations.index[-1])
    candidate_ids = [
        str(x) for x in X_perturbations.index
        if str(x) != explained_point_id
    ]

    target_class = X_perturbations.iloc[-1]["y_bb"]


    # Helpers

    def concept_key(concept):
        return frozenset(concept[0])


    purity_cache = {}

    def get_purity(concept):
        key = concept_key(concept)

        if key not in purity_cache:
            purity_cache[key] = purity(
                X_perturbations, concept, target_class
            )

        return purity_cache[key]


    # 1. Generate initial concepts

    concepts = []

    for _ in range(m):
        random_object_set = set(
            rng.choice(candidate_ids, size=k, replace=False)
        )
        random_object_set.add(explained_point_id)

        intent = ps.intent(random_object_set)
        concepts.append((ps.extent(intent), intent))

    scores = [get_purity(c) for c in concepts]


    # 2. Iteratively improve concepts pairwise

    join_cache = {}

    n_join_evaluations = 0
    n_cache_hits = 0
    n_replacements = 0

    for iteration in range(max_iterations):

        improved = False

        for i, j in combinations(range(m), 2):

            pair = (i, j)

            # Retrieve cached join or calculate it

            if pair not in join_cache:
                joined_concept = join(ps, concepts[i], concepts[j])
                joined_score = get_purity(joined_concept)

                join_cache[pair] = (joined_concept, joined_score)
                n_join_evaluations += 1

            else:
                joined_concept, joined_score = join_cache[pair]
                n_cache_hits += 1

            # Avoid inserting an existing concept

            joined_key = concept_key(joined_concept)

            if any(joined_key == concept_key(c) for c in concepts):
                continue

            # Identify the worse concept in the pair

            worse_idx = i if scores[i] <= scores[j] else j
            worse_score = scores[worse_idx]

            # Replace it if the join improves purity

            if joined_score > worse_score:

                if verbose:
                    print(
                        f"Iteration {iteration + 1}, pair ({i}, {j}): "
                        f"purity {worse_score:.4f} -> {joined_score:.4f}"
                    )

                concepts[worse_idx] = joined_concept
                scores[worse_idx] = joined_score

                n_replacements += 1
                improved = True

                # Invalidate only joins involving the replaced concept

                for cached_pair in list(join_cache):
                    if worse_idx in cached_pair:
                        del join_cache[cached_pair]

                # Restart pairwise search with updated collection

                break

        if not improved:
            break

    if verbose:
        print(f"Replacements: {n_replacements}")
        print(f"Join evaluations: {n_join_evaluations}")
        print(f"Cache hits: {n_cache_hits}")
        print(f"Remaining cached joins: {len(join_cache)}")
        print(f"Final concepts: {len(concepts)}")

    return concepts