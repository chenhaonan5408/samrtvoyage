-- SmartVoyage 总部 Agent（HQ）持久化记忆表。
-- 该脚本只做幂等建表（CREATE TABLE IF NOT EXISTS），不会修改或清理已有业务表。

CREATE TABLE IF NOT EXISTS hq_short_term_messages (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    session_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(128) NOT NULL DEFAULT 'default',
    role ENUM('user', 'assistant') NOT NULL,
    content MEDIUMTEXT NOT NULL,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (id),
    KEY idx_hq_stm_session_id (session_id, id),
    KEY idx_hq_stm_user_id (user_id, id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS hq_user_preferences (
    user_id VARCHAR(128) NOT NULL,
    preference_key VARCHAR(64) NOT NULL,
    preference_value VARCHAR(255) NOT NULL,
    source_text VARCHAR(500) NOT NULL DEFAULT '',
    updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
        ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (user_id, preference_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS hq_entity_history (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    session_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(128) NOT NULL DEFAULT 'default',
    entity_type VARCHAR(32) NOT NULL,
    entity_value VARCHAR(191) NOT NULL,
    occurrences INT UNSIGNED NOT NULL DEFAULT 1,
    first_seen_at DATETIME(6) NOT NULL,
    last_seen_at DATETIME(6) NOT NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_hq_entity_session_value (session_id, entity_type, entity_value),
    KEY idx_hq_entity_recent (session_id, last_seen_at, id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS hq_task_contexts (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    task_id VARCHAR(64) NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(128) NOT NULL DEFAULT 'default',
    user_input MEDIUMTEXT NOT NULL,
    route VARCHAR(32) NOT NULL,
    intents_json MEDIUMTEXT NOT NULL,
    agents_json TEXT NOT NULL,
    primary_agent VARCHAR(32) NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'running',
    plan_json MEDIUMTEXT NULL,
    results_json MEDIUMTEXT NULL,
    answer MEDIUMTEXT NULL,
    error_text TEXT NULL,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
        ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (id),
    UNIQUE KEY uq_hq_task_id (task_id),
    KEY idx_hq_task_session_recent (session_id, id),
    KEY idx_hq_task_user_recent (user_id, id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
