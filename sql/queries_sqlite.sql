-- Контрольные запросы (до индексов)
SELECT COUNT(*) AS cnt FROM observations;

SELECT c.site_country, COUNT(*) AS n, AVG(o.obs_value) AS avg_val
FROM observations o
JOIN countries c ON o.country_fk = c.country_pk
GROUP BY c.site_country
ORDER BY n DESC;

SELECT COUNT(*) AS cnt
FROM observations
WHERE obs_date BETWEEN '2020-01-01' AND '2020-12-31';

-- Индексы
CREATE INDEX idx_obs_date ON observations(obs_date);
CREATE INDEX idx_country_fk ON observations(country_fk);
CREATE INDEX idx_obs_value ON observations(obs_value);
CREATE INDEX idx_site_fk ON observations(site_fk);

-- Контрольные запросы (после индексов)
SELECT COUNT(*) AS cnt FROM observations;

SELECT c.site_country, COUNT(*) AS n, AVG(o.obs_value) AS avg_val
FROM observations o
JOIN countries c ON o.country_fk = c.country_pk
GROUP BY c.site_country
ORDER BY n DESC;

SELECT COUNT(*) AS cnt
FROM observations
WHERE obs_date BETWEEN '2020-01-01' AND '2020-12-31';