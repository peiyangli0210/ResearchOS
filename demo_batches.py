"""Run with Python alone. No network, credentials, or installed SDK required."""


def mock_embeddings(batch):
    # Return the local index and a toy vector in reverse order.
    rows = [
        (i, [float(ord(name) - ord("A") + 1), 0.0])
        for i, name in enumerate(batch)
    ]

    return rows[::-1]


papers = list("ABCDE")
batch_size = 2
vectors = []

for start in range(0, len(papers), batch_size):

    # Extract the current batch.
    batch = papers[start:start + batch_size]

    # Simulate a remote embedding API.
    rows = mock_embeddings(batch)

    print(
        "Input:",
        batch,
        "Returned indices:",
        [i for i, _ in rows]
    )

    # Restore the original input order.
    ordered = [
        vector
        for i, vector in sorted(
            rows,
            key=lambda row: row[0]
        )
    ]

    # Combine the current batch with previous results.
    vectors.extend(ordered)

print("Aligned pairs:", list(zip(papers, vectors)))

# Verify that every paper has the correct vector.
assert vectors == [
    [1., 0.],
    [2., 0.],
    [3., 0.],
    [4., 0.],
    [5., 0.]
]