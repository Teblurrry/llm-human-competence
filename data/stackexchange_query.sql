-- Run at https://data.stackexchange.com/softwareengineering/query/new
-- Export as CSV to data/human_answers.csv
--
-- Selection rationale (also documented in README):
--   accepted + score>=10  : proxy for an answer practitioners consider competent
--   length 800-3000       : reduces the length confound in surface features
--   created before 2021   : mitigates (does not eliminate) LLM training contamination

SELECT TOP 120
    q.Id            AS question_id,
    q.Title         AS question_title,
    q.Body          AS question_body,
    a.Id            AS answer_id,
    a.Body          AS answer_body,
    a.Score         AS answer_score
FROM Posts q
JOIN Posts a ON a.ParentId = q.Id
WHERE q.PostTypeId = 1
  AND a.PostTypeId = 2
  AND a.Id = q.AcceptedAnswerId
  AND a.Score >= 10
  AND LEN(a.Body) BETWEEN 800 AND 3000
  AND q.CreationDate < '2021-06-01'
ORDER BY a.Score DESC;
