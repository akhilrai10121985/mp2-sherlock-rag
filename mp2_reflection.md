# MP2 Reflection

## What worked

Adding the story title and section heading directly into the text we embedded-instead of only storing them as metadata—made a big difference. Along with increasing the chunk size from 500 to 750 characters (with 110 characters of overlap) and bumping `k` from 3 to 10, this helped the search find the exact sections needed for multi-part questions. Before doing this, asking who Jabez Wilson's pawnshop assistant was and what his real identity was (`q1`) kept pulling early parts of *The Red-Headed League* and missing *The Identity of the Assistant*, where John Clay is actually named. Once the section headings were part of the embeddings and `k` was larger, all 5 validation questions consistently hit the right story.

## What didn't work

I ran into two main issues while testing:

1. **Two-part questions missed the second half:** When a question asked two things at once—like `q1` (asking for both the assistant's alias and his real identity) or `q4` (asking for Colonel Stark's real name and what the press was actually making)—a single search mostly matched the first part of the question. Even when I tried splitting the question on `" and "`, the second half (`"what was his real identity"`) had the word `"his"` without a name attached, so it pulled chunks from other stories until I added section headings to the embeddings and interleaved the results.

2. **Strict string matching penalized good answers:** The validation script checks expected facts using an exact lowercase substring match (`fact.lower() in ans_lower`). Because of this, good answers were marked as misses over tiny formatting differences—like the model writing `"murder, theft, smashing, and forgery"` with an extra comma, or `"Mr. Breckinridge"` with a period—until I cleaned up the expected fact phrases.

## What I'd change

With another 5 hours, I would improve how multi-part questions are split or rewritten before searching, and make the fact checker in `validate_against()` a bit smarter. Splitting a question just on the word `" and "` can leave pronouns like `"his"` disconnected from who the question is about, so using a quick query-rewriting step—or trying hybrid search with reranking—would make retrieval much more reliable. I would also normalize punctuation (like periods and commas) when checking expected facts so valid answers don't lose points over minor wording differences.

## One surprise

I was surprised by how easily `gpt-4o-mini` could get a plot twist wrong when the final section of a story fell just outside the top `k` chunks. For example, on `q5_scandal_in_bohemia_irene_adler_outsmart`, when search pulled *The Execution* (where Irene Adler puts the photo back during the fire alarm) but missed *Irene Adler Wins* (where she later flees with Godfrey Norton and leaves a different photo and a letter), the model confidently answered that she left the compromising photograph behind. It showed me how much missing even one key chunk can change the answer, even in a small 5-story corpus.