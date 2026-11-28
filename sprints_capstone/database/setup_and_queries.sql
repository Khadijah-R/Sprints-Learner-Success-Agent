-- Sprints Learner Success Capstone
-- Database setup and analysis queries
-- Source: inspected sprints_learner_success.db
-- SQLite dialect

PRAGMA foreign_keys = ON;

-- 1. SCHEMA SETUP
-- Run this section in a new/empty SQLite database.

CREATE TABLE IF NOT EXISTS learners (
    learner_id TEXT PRIMARY KEY,
    cohort_city TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL,
    assessment_name TEXT NOT NULL,
    week_number INTEGER,
    score REAL,
    FOREIGN KEY (learner_id) REFERENCES learners(learner_id),
    UNIQUE (learner_id, assessment_name)
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL UNIQUE,
    feedback_text TEXT,
    FOREIGN KEY (learner_id) REFERENCES learners(learner_id)
);

CREATE TABLE IF NOT EXISTS dropout_outcomes (
    learner_id TEXT PRIMARY KEY,
    dropped_out INTEGER NOT NULL CHECK (dropped_out IN (0, 1)),
    FOREIGN KEY (learner_id) REFERENCES learners(learner_id)
);

-- 2. DATA AUDIT QUERIES

-- Row counts for each table
SELECT 'learners' AS table_name, COUNT(*) AS row_count FROM learners
UNION ALL
SELECT 'assessments', COUNT(*) FROM assessments
UNION ALL
SELECT 'feedback', COUNT(*) FROM feedback
UNION ALL
SELECT 'dropout_outcomes', COUNT(*) FROM dropout_outcomes;

-- Check duplicate learner IDs in source tables (should return no rows)
SELECT learner_id, COUNT(*) AS occurrences
FROM learners
GROUP BY learner_id
HAVING COUNT(*) > 1;

-- Check for assessment records without a matching learner (should return no rows)
SELECT a.*
FROM assessments AS a
LEFT JOIN learners AS l ON l.learner_id = a.learner_id
WHERE l.learner_id IS NULL;

-- Check for missing assessment scores
SELECT learner_id, assessment_name, week_number
FROM assessments
WHERE score IS NULL;

-- 3. OUTCOME SUMMARY

SELECT
    dropped_out,
    COUNT(*) AS learner_count
FROM dropout_outcomes
GROUP BY dropped_out
ORDER BY dropped_out;

-- 4. ASSESSMENT SUMMARY

SELECT
    assessment_name,
    week_number,
    COUNT(*) AS assessment_count,
    AVG(score) AS mean_score,
    MIN(score) AS minimum_score,
    MAX(score) AS maximum_score
FROM assessments
GROUP BY assessment_name, week_number
ORDER BY week_number, assessment_name;

-- 5. PERFORMANCE BY OUTCOME

SELECT
    d.dropped_out,
    COUNT(DISTINCT d.learner_id) AS learner_count,
    COUNT(a.score) AS recorded_assessments,
    AVG(a.score) AS mean_score
FROM dropout_outcomes AS d
LEFT JOIN assessments AS a ON a.learner_id = d.learner_id
GROUP BY d.dropped_out
ORDER BY d.dropped_out;

-- 6. MISSING ASSESSMENTS BY LEARNER

SELECT
    l.learner_id,
    l.cohort_city,
    COUNT(a.assessment_id) AS total_assessment_rows,
    SUM(CASE WHEN a.score IS NULL THEN 1 ELSE 0 END) AS missing_score_count
FROM learners AS l
LEFT JOIN assessments AS a ON a.learner_id = l.learner_id
GROUP BY l.learner_id, l.cohort_city
ORDER BY l.learner_id;

-- 7. WEEKLY PERFORMANCE BY DROPOUT OUTCOME

SELECT
    a.week_number,
    d.dropped_out,
    COUNT(a.score) AS recorded_scores,
    AVG(a.score) AS mean_weekly_score
FROM assessments AS a
JOIN dropout_outcomes AS d ON d.learner_id = a.learner_id
GROUP BY a.week_number, d.dropped_out
ORDER BY a.week_number, d.dropped_out;
