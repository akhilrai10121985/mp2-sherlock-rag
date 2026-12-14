# MP2 Reflection

## What worked

Adding the story title and section heading directly into the text we embedded—instead of only storing them as metadata—and bumping the chunk size from 500 to 750 characters (with 110 characters of overlap) at `k = 5` gave the best overall retrieval accuracy. Before doing this, asking who Jabez Wilson's pawnshop assistant was and what his real identity was (`q1`) kept pulling early parts of *The Red-Headed League* and missing *The Identity of the Assistant*, where John Clay is actually named. With 750-character chunks keeping more surrounding story context together and `k = 5` properly wired across the pipeline, all 5 validation questions hit the right story (`5/5` source-match) and reached our highest overall fact coverage (`24/31`).

## What didn't work

I ran into two main issues while testing:

1. **Two-part questions missed the second half:** When a question asked two things at once—like `q1` (asking for both the assistant's alias and his real identity) or `q2` (asking what killed Julia Stoner and how the method was discovered)—a single search mostly matched the first part of the question. Even when I tried splitting the question on `" and "`, the second half (`"what was his real identity"`) had the word `"his"` without a name attached, so it pulled chunks from other stories until I added section headings to the embeddings and interleaved the results.

2. **Strict string matching penalized good answers:** The validation script checks expected facts using an exact lowercase substring match (`fact.lower() in ans_lower`). Because of this, good answers were marked as misses over tiny formatting differences—like the model writing `"murder, theft, smashing, and forgery"` with an extra comma, or `"Mr. Breckinridge"` with a period—and on `q3`, pulling extra chunks at higher `k` caused the model to summarize James Ryder's confession instead of repeating `"bird's crop"` or `"Peterson's wife"`, dropping the substring count even though the answer was still accurate.

## What I'd change

With another 5 hours, I would centralize configuration constants like chunk size and `k` in one place at the top of the script so every function (`retrieve`, `answer`, and `validate_against`) reads from a single setting, and I would improve how multi-part questions are rewritten before searching. Splitting a question just on `" and "` can leave pronouns like `"his"` disconnected from who the question is about, so using a quick query-rewriting step—or trying hybrid search with reranking—would make retrieval much more reliable.

## One surprise

I was surprised by how strongly chunk size and `k` interacted once I updated `k` in the right places and compared 500-character chunks against 750-character chunks across `k = 3` through `k = 10`. With 500-character chunks, I needed `k = 9` just to surface enough context for multi-part answers (`21/31` facts matched), whereas switching to 750-character chunks meant `k = 5` actually outperformed `k = 9` (`24/31` facts matched) while pulling fewer chunks per query. Increasing `k` past 5 on 750-character chunks actually lowered fact scores (`17/31` at `k = 9`) because extra chunks pushed the LLM to summarize different parts of the story instead of focusing on the core details.