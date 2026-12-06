package com.lit.fire.flame;

import com.google.gson.Gson;
import com.google.gson.JsonSyntaxException;
import org.apache.http.client.config.RequestConfig;
import org.apache.http.client.methods.CloseableHttpResponse;
import org.apache.http.client.methods.HttpPost;
import org.apache.http.entity.StringEntity;
import org.apache.http.impl.client.CloseableHttpClient;
import org.apache.http.impl.client.HttpClients;
import org.apache.http.util.EntityUtils;

import java.io.IOException;
import java.io.InputStream;
import java.sql.*;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.CompletionService;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorCompletionService;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

public class SentimentAnalysis {

    // Without an explicit timeout, a request the LLM server accepts but never responds to (e.g.
    // mid-crash or overloaded) blocks the calling thread forever - connectTimeout covers the TCP
    // handshake, socketTimeout covers waiting on a stalled response so callers fall through to the
    // existing 30s-sleep retry loop instead of hanging indefinitely.
    private static final RequestConfig HTTP_REQUEST_CONFIG = RequestConfig.custom()
            .setConnectTimeout(15000)
            .setSocketTimeout(120000)
            .build();

    // How long a failed or timed-out LLM call waits before it is retried. 60s rather than 30s: when the
    // cloud model is overloaded, retrying sooner only adds to the queue that is timing the calls out.
    private static final int RETRY_WAIT_SECONDS = 60;

    static final String DB_URL;
    static final String USER;
    static final String PASS;
    private static final String LLM_URL;
    private static final String PROMPT_MEDIA_MOVIE_TEMPLATE;
    private static final String PROMPT_MEDIA_MOVIE_INVALID_TEMPLATE;
    private static final String PROMPT_MEDIA_MOVIE_POSITIVE_TEMPLATE;
    private static final String PROMPT_MEDIA_MOVIE_NEGATIVE_TEMPLATE;
    private static final String PROMPT_MEDIA_MOVIE_NEUTRAL_TEMPLATE;
    private static final String PROMPT_MEDIA_CELEBRITY_INVALID_TEMPLATE;
    private static final String PROMPT_MEDIA_CELEBRITY_POSITIVE_TEMPLATE;
    private static final String PROMPT_MEDIA_CELEBRITY_NEGATIVE_TEMPLATE;
    private static final String PROMPT_MEDIA_CELEBRITY_NEUTRAL_TEMPLATE;
    private static final String PROMPT_MEDIA_CELEBRITY_TEMPLATE;
    private static final String PROMPT_POLITICS_POLITICIAN_TEMPLATE;
    private static final String PROMPT_POLITICS_CAMPAIGN_TEMPLATE;
    private static final String PROMPT_POLITICS_PARTY_TEMPLATE;
    private static final String PROMPT_CLASSIFICATION_MOVIE_TEMPLATE;
    private static final String PROMPT_PROMOTIONAL_MOVIE_TEMPLATE;
    private static final String PROMPT_PROMOTIONAL_YOUTUBE_TEMPLATE;

    // How many LLM calls the scoring loop keeps in flight at once (llm.parallelism, default 8).
    // The cloud model answers ~1s per call and handled 16 concurrent calls without a 429 in
    // testing; set it to 1 for the old one-at-a-time behaviour.
    private static final int LLM_PARALLELISM;
    private static final ExecutorService LLM_POOL;

    static {
        Properties props = new Properties();
        try (InputStream input = SentimentAnalysis.class.getClassLoader().getResourceAsStream("application.properties")) {
            if (input == null) {
                System.out.println("Sorry, unable to find application.properties");
                throw new RuntimeException("application.properties not found in the classpath");
            }
            props.load(input);
            DB_URL = props.getProperty("db.url");
            USER = props.getProperty("db.user");
            PASS = props.getProperty("db.password");
            LLM_URL = props.getProperty("llm.url");
            PROMPT_MEDIA_MOVIE_TEMPLATE = props.getProperty("prompt.media.movie");
            PROMPT_MEDIA_MOVIE_INVALID_TEMPLATE = props.getProperty("prompt.media.movie.invalid");
            PROMPT_MEDIA_MOVIE_POSITIVE_TEMPLATE = props.getProperty("prompt.media.movie.positive");
            PROMPT_MEDIA_MOVIE_NEGATIVE_TEMPLATE = props.getProperty("prompt.media.movie.negative");
            PROMPT_MEDIA_MOVIE_NEUTRAL_TEMPLATE = props.getProperty("prompt.media.movie.neutral");
            PROMPT_MEDIA_CELEBRITY_INVALID_TEMPLATE = props.getProperty("prompt.media.celebrity.invalid");
            PROMPT_MEDIA_CELEBRITY_POSITIVE_TEMPLATE = props.getProperty("prompt.media.celebrity.positive");
            PROMPT_MEDIA_CELEBRITY_NEGATIVE_TEMPLATE = props.getProperty("prompt.media.celebrity.negative");
            PROMPT_MEDIA_CELEBRITY_NEUTRAL_TEMPLATE = props.getProperty("prompt.media.celebrity.neutral");
            PROMPT_MEDIA_CELEBRITY_TEMPLATE = props.getProperty("prompt.media.celebrity");
            PROMPT_POLITICS_POLITICIAN_TEMPLATE = props.getProperty("prompt.politics.politician");
            PROMPT_POLITICS_CAMPAIGN_TEMPLATE = props.getProperty("prompt.politics.campaign");
            PROMPT_POLITICS_PARTY_TEMPLATE = props.getProperty("prompt.politics.party");
            PROMPT_CLASSIFICATION_MOVIE_TEMPLATE = props.getProperty("prompt.classification.movie");
            PROMPT_PROMOTIONAL_MOVIE_TEMPLATE = props.getProperty("prompt.promotional.movie");
            PROMPT_PROMOTIONAL_YOUTUBE_TEMPLATE = props.getProperty("prompt.promotional.youtube.movie");
            LLM_PARALLELISM = Math.max(1, Integer.parseInt(System.getProperty("llm.parallelism", props.getProperty("llm.parallelism", "8")).trim()));
            LLM_POOL = Executors.newFixedThreadPool(LLM_PARALLELISM, r -> {
                Thread t = new Thread(r, "llm-call");
                t.setDaemon(true);
                return t;
            });
        } catch (IOException ex) {
            throw new RuntimeException("Error loading application.properties", ex);
        }
    }

    // Max rows each sentiment/classification step handles per loop pass, so every step and table
    // gets a turn every pass instead of one step draining a huge backlog first.
    private static final int PASS_LIMIT = 200;

    // Each sentiment prompt (the initial category prompt, then the .invalid/.positive/.negative/
    // .neutral refinement prompts) is applied to a row at most once. The names of the prompts that
    // have already run are recorded in the row's sentiment_passes array, and every pass skips rows
    // that already carry its name - so restarting the service doesn't re-run the LLM over rows it
    // has already scored. Clearing sentiment_passes (e.g. to '{}') re-queues a row for every pass.
    private static final String PASS_INITIAL = "initial";
    private static final String PASS_INVALID = "invalid";
    private static final String PASS_POSITIVE = "positive";
    private static final String PASS_NEGATIVE = "negative";
    private static final String PASS_NEUTRAL = "neutral";
    // The promotional check (prompt.promotional.movie). Versioned so a stricter definition can re-run
    // over every post: bump the name and each relevant post is checked once more.
    private static final String PASS_PROMO = "promo_v2";
    // YouTube comments get their own check (prompt.promotional.youtube.movie): the video title is context,
    // the comment alone is judged. Every scored comment is re-checked once under this name, whatever
    // promo_v2 said.
    private static final String PASS_PROMO_YT = "promo_yt_v3";
    private static final String[] SENTIMENT_TABLES = {"x_posts", "instagram_posts", "youtube_comments", "reddit_posts"};
    // mentions.platform for each source table (the copier's names).
    private static final Map<String, String> MENTION_PLATFORM = Map.of(
            "x_posts", "X", "instagram_posts", "INSTAGRAM", "youtube_comments", "YOUTUBE", "reddit_posts", "REDDIT");
    // The classification prompt's content_intent for a post that isn't about the film at all (a generic
    // title such as "Train" or "Father" matching everyday posts). Such a post is invalid: see invalidateIrrelevant.
    private static final String INTENT_IRRELEVANT = "irrelevant";

    public static void main(String[] args) {
        // Must finish before any pass starts, since every pass query filters on sentiment_passes.
        try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
            for (String table : SENTIMENT_TABLES) {
                ensureSentimentPassesColumn(conn, table);
            }
        } catch (SQLException e) {
            throw new RuntimeException("Failed to set up sentiment_passes tracking column", e);
        }

        ExecutorService executor = Executors.newFixedThreadPool(5);
        try {
            executor.submit(() -> {
                // Poll continuously: drain both tables, wait, then re-check for rows that
                // data collection inserted in the meantime. Runs until the process is stopped.
                // A dropped connection (e.g. Postgres restarting) reconnects after a minute instead
                // of ending the loop, so the service keeps scoring new posts unattended.
                long pollIntervalMillis = TimeUnit.MINUTES.toMillis(5);
                long reconnectDelayMillis = TimeUnit.MINUTES.toMillis(1);
                while (!Thread.currentThread().isInterrupted()) {
                    try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
                        while (!Thread.currentThread().isInterrupted()) {
                            markRetweets(conn);
                            // Catches the backlog on the first pass, and any post the copier re-copied
                            // into mentions while it was being invalidated.
                            for (String table : SENTIMENT_TABLES) {
                                invalidateIrrelevant(conn, table, null);
                            }
                            // Rows sent for initial scoring this pass. Classification isn't counted:
                            // a row it can't classify stays eligible and would keep the loop spinning.
                            int scored = 0;
                            scored += processTable(conn, "x_posts", "created_at");
                            processClassification(conn, "x_posts", "created_at");
                            scored += processTable(conn, "instagram_posts", "timestamp");
                            processClassification(conn, "instagram_posts", "timestamp");
                            scored += processTableYoutube(conn, "published_at");
                            processClassificationYoutube(conn, "published_at");
                            scored += processRedditPosts(conn);
                            processClassificationReddit(conn, "created_at");
                            // Counted like scoring, so the loop keeps going until the backlog of
                            // posts without the promotional check is cleared.
                            scored += processPromotional(conn, "x_posts", "created_at", "text");
                            scored += processPromotional(conn, "instagram_posts", "timestamp", "text");
                            scored += processPromotionalYoutube(conn, null, false);
                            scored += processPromotional(conn, "reddit_posts", "created_at",
                                    "CASE WHEN text IS NULL OR TRIM(text) = '' THEN title ELSE title || E'\\n' || text END");
                            // Go straight into the next pass while there is a backlog; only wait
                            // for new posts once a pass found nothing left to score.
                            if (scored == 0) {
                                Thread.sleep(pollIntervalMillis);
                            }
                        }
                    } catch (SQLException | RuntimeException e) {
                        // RuntimeException too: an unexpected bug in one pass would otherwise end
                        // this task silently (the executor swallows it) and scoring would stop.
                        System.err.println("Error in the scoring loop: " + e
                                + ". Reconnecting in " + TimeUnit.MILLISECONDS.toSeconds(reconnectDelayMillis) + "s...");
                        e.printStackTrace();
                        try {
                            Thread.sleep(reconnectDelayMillis);
                        } catch (InterruptedException ie) {
                            Thread.currentThread().interrupt();
                        }
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }
            });
//            executor.submit(() -> {
//                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
//                    processTable(conn, "instagram_posts");
//                } catch (SQLException e) {
//                    System.err.println("Error processing instagram_posts: " + e.getMessage());
//                }
//            });
//            executor.submit(() -> {
//                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
//                    processTable(conn, "youtube_comments");
//                } catch (SQLException e) {
//                    System.err.println("Error processing youtube_comments: " + e.getMessage());
//                }
//            });
//            executor.submit(() -> {
//                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
//                    processRedditPosts(conn);
//                } catch (SQLException e) {
//                    System.err.println("Error processing reddit_posts: " + e.getMessage());
//                }
//            });
            executor.submit(() -> {
                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
                    processTableFilterInvalidPosts(conn, "x_posts", "created_at");
                    processTableFilterPositivePosts(conn, "x_posts", "created_at");
                    processTableFilterNegativePosts(conn, "x_posts", "created_at");
                    processTableFilterNeutralPosts(conn, "x_posts", "created_at");
                } catch (SQLException e) {
                    System.err.println("Error processing x_posts: " + e.getMessage());
                }
            });
//            executor.submit(() -> {
//                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
//                    processTableFilterPositivePosts(conn, "x_posts");
//                } catch (SQLException e) {
//                    System.err.println("Error processing x_posts: " + e.getMessage());
//                }
//            });
//            executor.submit(() -> {
//                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
//                    processTableFilterNegativePosts(conn, "x_posts");
//                } catch (SQLException e) {
//                    System.err.println("Error processing x_posts: " + e.getMessage());
//                }
//            });
//            executor.submit(() -> {
//                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
//                    processTableFilterNeutralPosts(conn, "x_posts");
//                } catch (SQLException e) {
//                    System.err.println("Error processing x_posts: " + e.getMessage());
//                }
//            });
            executor.submit(() -> {
                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
                    processTableFilterInvalidPosts(conn, "youtube_comments", "published_at");
                    processTableFilterPositivePosts(conn, "youtube_comments", "published_at");
                    processTableFilterNegativePosts(conn, "youtube_comments", "published_at");
                    processTableFilterNeutralPosts(conn, "youtube_comments", "published_at");
                } catch (SQLException e) {
                    System.err.println("Error processing x_posts: " + e.getMessage());
                }
            });
            executor.submit(() -> {
                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
                    processTableFilterInvalidPosts(conn, "instagram_posts", "timestamp");
                    processTableFilterPositivePosts(conn, "instagram_posts", "timestamp");
                    processTableFilterNegativePosts(conn, "instagram_posts", "timestamp");
                    processTableFilterNeutralPosts(conn, "instagram_posts", "timestamp");
                } catch (SQLException e) {
                    System.err.println("Error processing instagram_posts: " + e.getMessage());
                }
            });
            executor.submit(() -> {
                try (Connection conn = DriverManager.getConnection(DB_URL, USER, PASS)) {
                    processRedditPostsFilterInvalidPosts(conn, "created_at");
                    processRedditPostsFilterPositivePosts(conn, "created_at");
                    processRedditPostsFilterNegativePosts(conn, "created_at");
                    processRedditPostsFilterNeutralPosts(conn, "created_at");
                } catch (SQLException e) {
                    System.err.println("Error processing reddit_posts: " + e.getMessage());
                }
            });
        } finally {
            // shutdown() only stops new submissions: the one-shot refinement tasks finish on their
            // own, and the polling task above runs until the process is stopped. Previously this
            // waited 60 minutes and then called shutdownNow(), which interrupted the polling loop
            // and made the whole service exit after about an hour.
            executor.shutdown();
            try {
                while (!executor.awaitTermination(1, TimeUnit.DAYS)) {
                    // keep waiting - the polling loop is meant to run indefinitely
                }
            } catch (InterruptedException e) {
                executor.shutdownNow();
                Thread.currentThread().interrupt();
            }
        }
    }

    @FunctionalInterface
    private interface LlmCall<T> {
        T call(String[] row) throws IOException;
    }

    @FunctionalInterface
    private interface RowWriter<T> {
        void write(String[] row, T result) throws SQLException;
    }

    // Runs the LLM call for every row on LLM_POOL (LLM_PARALLELISM at a time) and writes each result
    // on the calling thread as soon as it arrives, so the shared JDBC connection is only ever used by
    // one thread. A row whose call fails (after callSentimentApi's own retries) is logged and
    // skipped without writing anything, exactly as the old sequential loops did.
    private static <T> void runLlmBatch(String label, List<String[]> rows, LlmCall<T> call, RowWriter<T> writer)
            throws SQLException {
        CompletionService<T> completion = new ExecutorCompletionService<>(LLM_POOL);
        Map<Future<T>, String[]> rowOf = new IdentityHashMap<>();
        for (String[] row : rows) {
            rowOf.put(completion.submit(() -> call.call(row)), row);
        }
        try {
            for (int i = 0; i < rows.size(); i++) {
                Future<T> done = completion.take();
                String[] row = rowOf.get(done);
                try {
                    writer.write(row, done.get());
                } catch (ExecutionException e) {
                    Throwable cause = e.getCause();
                    System.err.println("Error calling LLM for " + label + " ID: " + row[0] + ". "
                            + (cause instanceof IOException ? cause.getMessage() : String.valueOf(cause)));
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } finally {
            // Only does anything if we bailed out early (interrupt or a DB error while writing).
            for (Future<T> f : rowOf.keySet()) {
                f.cancel(true);
            }
        }
    }

    // Adds the sentiment_passes column the first time the service runs against a table. Rows that
    // already have a sentiment_score were scored by the initial prompt before tracking existed, so
    // they're backfilled as having had that pass; nothing is known about which refinement prompts
    // already ran on them, so those each run once more and are then recorded.
    private static void ensureSentimentPassesColumn(Connection conn, String tableName) throws SQLException {
        String existsSql = "SELECT 1 FROM information_schema.columns" +
                " WHERE table_schema = current_schema() AND table_name = ? AND column_name = 'sentiment_passes'";
        try (PreparedStatement pstmt = conn.prepareStatement(existsSql)) {
            pstmt.setString(1, tableName);
            try (ResultSet rs = pstmt.executeQuery()) {
                if (rs.next()) {
                    return;
                }
            }
        }

        boolean autoCommit = conn.getAutoCommit();
        conn.setAutoCommit(false);
        try (Statement stmt = conn.createStatement()) {
            stmt.executeUpdate("ALTER TABLE " + tableName + " ADD COLUMN sentiment_passes TEXT[] NOT NULL DEFAULT '{}'");
            int backfilled = stmt.executeUpdate("UPDATE " + tableName + " SET sentiment_passes = ARRAY['" + PASS_INITIAL + "']" +
                    " WHERE sentiment_score IS NOT NULL");
            conn.commit();
            System.out.println("Added sentiment_passes to " + tableName + "; marked " + backfilled + " already-scored rows as initial-pass done");
        } catch (SQLException e) {
            conn.rollback();
            throw e;
        } finally {
            conn.setAutoCommit(autoCommit);
        }
    }

    // Called once a prompt has produced a result for the row (whether or not that result changed the
    // stored score), so the same prompt is never run on the row again. Not called when the LLM call
    // itself failed (IOException), so those rows are retried on a later pass.
    private static void markPassDone(Connection conn, String tableName, String id, String pass) throws SQLException {
        String sql = "UPDATE " + tableName + " SET sentiment_passes = array_append(sentiment_passes, ?)" +
                " WHERE id = ? AND NOT (? = ANY(sentiment_passes))";
        try (PreparedStatement pstmt = conn.prepareStatement(sql)) {
            pstmt.setString(1, pass);
            pstmt.setString(2, id);
            pstmt.setString(3, pass);
            pstmt.executeUpdate();
        }
    }

    // Retweets carry a deterministic "RT @user: " prefix in the raw text, so this is checked
    // directly in SQL rather than burning an LLM call on it.
    private static void markRetweets(Connection conn) throws SQLException {
        String sql = "UPDATE x_posts SET is_retweet = true WHERE text LIKE 'RT @%' AND is_retweet = false";
        try (Statement stmt = conn.createStatement()) {
            int updated = stmt.executeUpdate(sql);
            if (updated > 0) {
                System.out.println("Marked " + updated + " x_posts rows as retweets");
            }
        }
    }

    private static int processRedditPosts(Connection conn) throws SQLException {
        // Newest first and capped like the other tables, so a big Reddit backlog doesn't hold up
        // the rest of the loop.
        String sql = "SELECT id, title, text, keyword, sentiment_category FROM reddit_posts" +
                " WHERE keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND NOT ('" + PASS_INITIAL + "' = ANY(sentiment_passes))" +
                " ORDER BY created_at DESC NULLS LAST LIMIT " + PASS_LIMIT;
        List<String[]> batch = new ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                batch.add(new String[]{
                        rs.getString("id"),
                        rs.getString("title"),
                        rs.getString("text"),
                        rs.getString("keyword"),
                        rs.getString("sentiment_category")
                });
            }
        }

        runLlmBatch("reddit_posts sentiment", batch,
                row -> getRedditSentiment(row[1], row[2], row[3], row[4]),
                (row, sentimentResponse) -> {
                    System.out.println("Updating sentiment score for id: " + row[0] + ", keyword: " + row[3] + ", score: " + sentimentResponse.getPositivityScore());
                    updateSentimentScore(conn, "reddit_posts", row[0], sentimentResponse);
                    markPassDone(conn, "reddit_posts", row[0], PASS_INITIAL);
                });
        return batch.size();
    }

    // Reddit posts carry a separate title and body, so score both and average them rather
    // than scoring a single text column like the other platforms.
    private static SentimentResponse getRedditSentiment(String title, String text, String keyword, String category) throws IOException {
        if (text != null && !text.trim().isEmpty()) {
            SentimentResponse titleSentiment = getAverageSentimentScore(title, keyword, category);
            SentimentResponse textSentiment = getAverageSentimentScore(text, keyword, category);
            SentimentResponse combined = new SentimentResponse();
            combined.setPositivityScore((titleSentiment.getPositivityScore() + textSentiment.getPositivityScore()) / 2);
            combined.setCategory(textSentiment.getCategory());
            combined.setIsPromotional(combinePromotional(titleSentiment.getIsPromotional(), textSentiment.getIsPromotional()));
            return combined;
        }
        return getAverageSentimentScore(title, keyword, category);
    }

    // Either half being promotional (e.g. a promotional title with a neutral body, or vice
    // versa) is enough to mark the whole Reddit post as promotional.
    private static Boolean combinePromotional(Boolean a, Boolean b) {
        if (a == null && b == null) {
            return null;
        }
        return Boolean.TRUE.equals(a) || Boolean.TRUE.equals(b);
    }

    // The invalid-post prompts answer with a relevance flag: -1 = not about the entity, 1000 = keep.
    // Only an exact -1 invalidates. The model sometimes slips into scoring sentiment instead (0, 1, 100
    // or -1000 for a harsh review), and treating those as "invalid" used to drop genuine negative posts.
    static boolean isInvalidFlag(SentimentResponse response) {
        long score = Math.round(response.getPositivityScore());
        if (score != -1 && score != 1000) {
            System.out.println("Invalid-post check returned " + score + " (expected -1 or 1000); keeping the post");
        }
        return score == -1;
    }

    private static void processRedditPostsFilterInvalidPosts(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, title, text, keyword, sentiment_category FROM reddit_posts WHERE sentiment_score IS NOT NULL AND sentiment_score > 0" +
                " AND NOT ('" + PASS_INVALID + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String title = rs.getString("title");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".invalid";
                        SentimentResponse sentimentResponse = getRedditSentiment(title, text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (invalid posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        if (isInvalidFlag(sentimentResponse)) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, "reddit_posts", id, sentimentResponse);
                        }
                        markPassDone(conn, "reddit_posts", id, PASS_INVALID);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for reddit_posts ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static void processRedditPostsFilterPositivePosts(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, title, text, keyword, sentiment_category FROM reddit_posts WHERE sentiment_score IS NOT NULL AND sentiment_score >= 75" +
                " AND NOT ('" + PASS_POSITIVE + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String title = rs.getString("title");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".positive";
                        SentimentResponse sentimentResponse = getRedditSentiment(title, text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (positive posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        if (sentimentResponse.getPositivityScore() >= 75) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, "reddit_posts", id, sentimentResponse);
                        }
                        markPassDone(conn, "reddit_posts", id, PASS_POSITIVE);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for reddit_posts ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static void processRedditPostsFilterNegativePosts(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, title, text, keyword, sentiment_category FROM reddit_posts WHERE sentiment_score IS NOT NULL AND sentiment_score <= 50" +
                " AND NOT ('" + PASS_NEGATIVE + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String title = rs.getString("title");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".negative";
                        SentimentResponse sentimentResponse = getRedditSentiment(title, text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (negative posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        // 1-50 = negative; 51-75 = the prompt found no opinion against the film, so the post
                        // moves up to neutral (before, a no-opinion post stuck here was saved as 50 = NEGATIVE).
                        double negScore = sentimentResponse.getPositivityScore();
                        if (negScore >= 1 && negScore <= 75) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, "reddit_posts", id, sentimentResponse);
                        }
                        markPassDone(conn, "reddit_posts", id, PASS_NEGATIVE);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for reddit_posts ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static void processRedditPostsFilterNeutralPosts(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, title, text, keyword, sentiment_category FROM reddit_posts WHERE sentiment_score IS NOT NULL AND sentiment_score > 50 AND sentiment_score < 75" +
                " AND NOT ('" + PASS_NEUTRAL + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String title = rs.getString("title");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".neutral";
                        SentimentResponse sentimentResponse = getRedditSentiment(title, text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (neutral posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        if (sentimentResponse.getPositivityScore() > 50 && sentimentResponse.getPositivityScore() < 75) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, "reddit_posts", id, sentimentResponse);
                        }
                        markPassDone(conn, "reddit_posts", id, PASS_NEUTRAL);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for reddit_posts ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static int processTable(Connection conn, String tableName, String timestampColumn) throws SQLException {
        // Only score rows the initial prompt hasn't run on yet, newest timestamp first, in a capped
        // pass so classification still gets a turn. Rows already scored (including those scored 0)
        // are never re-sent to the LLM - see sentiment_passes.
        String sql = "SELECT id, text, keyword, sentiment_category FROM " + tableName +
                " WHERE text IS NOT NULL AND TRIM(text) <> ''" +
                " AND keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND NOT ('" + PASS_INITIAL + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST LIMIT " + PASS_LIMIT;

        // Buffer into memory and close the ResultSet before issuing updates.
        java.util.List<String[]> batch = new java.util.ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                batch.add(new String[]{
                        rs.getString("id"),
                        rs.getString("text"),
                        rs.getString("keyword"),
                        rs.getString("sentiment_category")
                });
            }
        }

        runLlmBatch(tableName + " sentiment", batch,
                row -> getAverageSentimentScore(row[1], row[2], row[3]),
                (row, sentimentResponse) -> {
                    System.out.println("Updating sentiment score for id (generic): " + row[0] + ", keyword: " + row[2] + ", score: " + sentimentResponse.getPositivityScore());
                    updateSentimentScore(conn, tableName, row[0], sentimentResponse);
                    markPassDone(conn, tableName, row[0], PASS_INITIAL);
                });
        return batch.size();
    }

    // Asks prompt.promotional.movie, on its own, whether each relevant movie post (scored above 0) is
    // promotion rather than a viewer's own opinion, and stores the answer in is_promotional, replacing
    // what the sentiment prompt guessed. The Whistle Score leaves promotional posts out. Runs once per
    // post (PASS_PROMO), newest first and capped per pass; older posts are backfilled the same way.
    static int processPromotional(Connection conn, String tableName, String timestampColumn, String textExpr)
            throws SQLException {
        return processPromotional(conn, tableName, timestampColumn, textExpr, null);
    }

    // entityId: only posts linked to that film in mentions (PromoBackfillBatch checks small films first).
    static int processPromotional(Connection conn, String tableName, String timestampColumn, String textExpr, Long entityId)
            throws SQLException {
        if (PROMPT_PROMOTIONAL_MOVIE_TEMPLATE == null) {
            return 0;
        }
        String sql = "SELECT id, " + textExpr + " AS body, keyword, author FROM " + tableName +
                " WHERE sentiment_score > 0 AND sentiment_category = 'media.movie'" +
                " AND keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND '" + PASS_INITIAL + "' = ANY(sentiment_passes)" +
                " AND NOT ('" + PASS_PROMO + "' = ANY(sentiment_passes))" +
                (entityId == null ? "" : " AND id IN (SELECT m.post_id FROM mentions m JOIN mention_entities me" +
                        " ON me.mention_id = m.id WHERE me.managed_entity_id = " + entityId.longValue() + ")") +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST LIMIT " + PASS_LIMIT;
        List<String[]> batch = new ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                batch.add(new String[]{rs.getString("id"), rs.getString("body"), rs.getString("keyword"), rs.getString("author")});
            }
        }
        String update = "UPDATE " + tableName + " SET is_promotional = ? WHERE id = ?";
        runLlmBatch(tableName + " promotional", batch,
                row -> {
                    String body = row[1] == null ? "" : row[1];
                    String author = row[3] == null ? "unknown" : row[3].replace("{", "(").replace("}", ")");
                    return callSentimentApi(PROMPT_PROMOTIONAL_MOVIE_TEMPLATE.replace("{author}", author), body, row[2]);
                },
                (row, response) -> {
                    Boolean promo = response.getIsPromotional();
                    if (promo != null) {
                        try (PreparedStatement pstmt = conn.prepareStatement(update)) {
                            pstmt.setBoolean(1, promo);
                            pstmt.setString(2, row[0]);
                            pstmt.executeUpdate();
                        }
                    }
                    // A reply without the flag (prose, bad JSON) is not retried forever: the sentiment
                    // prompt's own guess stays.
                    markPassDone(conn, tableName, row[0], PASS_PROMO);
                });
        if (!batch.isEmpty()) {
            System.out.println("Promotional check: " + batch.size() + " " + tableName + " row(s)");
        }
        return batch.size();
    }

    // The promotional check for YouTube comments: like processPromotional, but the video title goes to the
    // prompt as context ({video_title}) and only the comment is judged (PASS_PROMO_YT). entityId: only that
    // film's comments. dryRun: print each verdict next to the stored flag and write nothing.
    static int processPromotionalYoutube(Connection conn, Long entityId, boolean dryRun) throws SQLException {
        if (PROMPT_PROMOTIONAL_YOUTUBE_TEMPLATE == null) {
            return 0;
        }
        String sql = "SELECT id, text, keyword, author, video_title, is_promotional FROM youtube_comments" +
                " WHERE sentiment_score > 0 AND sentiment_category = 'media.movie'" +
                " AND text IS NOT NULL AND TRIM(text) <> ''" +
                " AND keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND '" + PASS_INITIAL + "' = ANY(sentiment_passes)" +
                " AND NOT ('" + PASS_PROMO_YT + "' = ANY(sentiment_passes))" +
                (entityId == null ? "" : " AND id IN (SELECT m.post_id FROM mentions m JOIN mention_entities me" +
                        " ON me.mention_id = m.id WHERE m.platform = 'YOUTUBE' AND me.managed_entity_id = " + entityId.longValue() + ")") +
                " ORDER BY published_at DESC NULLS LAST LIMIT " + PASS_LIMIT;
        List<String[]> batch = new ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                batch.add(new String[]{rs.getString("id"), rs.getString("text"), rs.getString("keyword"),
                        rs.getString("author"), rs.getString("video_title"), String.valueOf(rs.getObject("is_promotional"))});
            }
        }
        String update = "UPDATE youtube_comments SET is_promotional = ? WHERE id = ?";
        runLlmBatch("youtube_comments promotional", batch,
                row -> {
                    String author = row[3] == null ? "unknown" : row[3].replace("{", "(").replace("}", ")");
                    String title = row[4] == null || row[4].isBlank() ? "unknown"
                            : row[4].replace("{", "(").replace("}", ")").replace("\"", "'");
                    String prompt = PROMPT_PROMOTIONAL_YOUTUBE_TEMPLATE.replace("{author}", author).replace("{video_title}", title);
                    return callSentimentApi(prompt, row[1], row[2]);
                },
                (row, response) -> {
                    Boolean promo = response.getIsPromotional();
                    if (dryRun) {
                        System.out.println("YT PROMO DRY RUN | was " + row[5] + " -> " + promo + " | " +
                                row[1].replaceAll("\\s+", " ") + " | " + response.getReason());
                        return;
                    }
                    if (promo != null) {
                        try (PreparedStatement pstmt = conn.prepareStatement(update)) {
                            pstmt.setBoolean(1, promo);
                            pstmt.setString(2, row[0]);
                            pstmt.executeUpdate();
                        }
                    }
                    markPassDone(conn, "youtube_comments", row[0], PASS_PROMO_YT);
                });
        if (!batch.isEmpty()) {
            System.out.println("Promotional check: " + batch.size() + " youtube_comments row(s)" + (dryRun ? " (dry run)" : ""));
        }
        return batch.size();
    }

    // YouTube comments are replies to a video, not self-contained posts - a short reaction like
    // "Super" or "can't wait!" has no keyword or cinematic anchor of its own, so scoring/classifying
    // the comment text alone starves the LLM of the context it needs to tell a genuine fan reaction
    // apart from an unrelated comment that happened to be scraped under this keyword. Prefixing the
    // video title (mirrors how reddit's title+text combination gives the LLM the same kind of anchor).
    private static int processTableYoutube(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, text, video_title, keyword, sentiment_category FROM youtube_comments" +
                " WHERE text IS NOT NULL AND TRIM(text) <> ''" +
                " AND keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND NOT ('" + PASS_INITIAL + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST LIMIT " + PASS_LIMIT;

        java.util.List<String[]> batch = new java.util.ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                batch.add(new String[]{
                        rs.getString("id"),
                        rs.getString("text"),
                        rs.getString("video_title"),
                        rs.getString("keyword"),
                        rs.getString("sentiment_category")
                });
            }
        }

        runLlmBatch("youtube_comments sentiment", batch,
                row -> {
                    String videoTitle = row[2];
                    String combinedText = (videoTitle != null && !videoTitle.trim().isEmpty()) ? videoTitle + "\n" + row[1] : row[1];
                    return getAverageSentimentScore(combinedText, row[3], row[4]);
                },
                (row, sentimentResponse) -> {
                    System.out.println("Updating sentiment score for youtube_comments id: " + row[0] + ", keyword: " + row[3] + ", score: " + sentimentResponse.getPositivityScore());
                    updateSentimentScore(conn, "youtube_comments", row[0], sentimentResponse);
                    markPassDone(conn, "youtube_comments", row[0], PASS_INITIAL);
                });
        return batch.size();
    }

    private static void processClassificationYoutube(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, text, video_title, keyword, author, entity, " + timestampColumn + " AS posted FROM youtube_comments" +
                " WHERE text IS NOT NULL AND TRIM(text) <> ''" +
                " AND keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND sentiment_category = 'media.movie'" +
                " AND author_type IS NULL" +
                // Only relevant rows (score > 0) reach mentions; capped so the loop keeps cycling.
                " AND sentiment_score > 0" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST LIMIT " + PASS_LIMIT;
        List<String[]> batch = new ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                String text = rs.getString("text");
                String videoTitle = rs.getString("video_title");
                batch.add(new String[]{
                        rs.getString("id"),
                        (videoTitle != null && !videoTitle.trim().isEmpty()) ? videoTitle + "\n" + text : text,
                        rs.getString("keyword"),
                        rs.getString("author"),
                        rs.getString("entity"),
                        postDay(rs.getTimestamp("posted"))
                });
            }
        }
        if (batch.isEmpty()) return;
        Map<String, String> films = loadFilmContexts(conn);

        runLlmBatch("youtube_comments classification", batch,
                // youtube_comments.keyword holds the entity name, so it is the fallback lookup key
                row -> getContentClassification(row[1], row[2], row[3], filmContext(films, row[4], row[2], row[5])),
                (row, classificationResponse) -> {
                    System.out.println("Updating classification for youtube_comments id: " + row[0] + ", author_type: " + classificationResponse.getAuthorType());
                    updateClassification(conn, "youtube_comments", row[0], classificationResponse);
                });
    }

    // Classification (author_type/content_intent/predicted_region/topic_category) is only defined
    // for media.movie today, and unlike sentiment it doesn't need periodic recomputation, so this
    // only processes rows that haven't been classified yet.
    private static void processClassification(Connection conn, String tableName, String timestampColumn) throws SQLException {
        String sql = "SELECT id, text, keyword, author, entity, " + timestampColumn + " AS posted FROM " + tableName +
                " WHERE text IS NOT NULL AND TRIM(text) <> ''" +
                " AND keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND sentiment_category = 'media.movie'" +
                " AND author_type IS NULL" +
                // Only relevant rows (score > 0) reach mentions; capped so the loop keeps cycling.
                " AND sentiment_score > 0" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST LIMIT " + PASS_LIMIT;
        List<String[]> batch = new ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                batch.add(new String[]{
                        rs.getString("id"),
                        rs.getString("text"),
                        rs.getString("keyword"),
                        rs.getString("author"),
                        rs.getString("entity"),
                        postDay(rs.getTimestamp("posted"))
                });
            }
        }
        if (batch.isEmpty()) return;
        Map<String, String> films = loadFilmContexts(conn);

        runLlmBatch(tableName + " classification", batch,
                row -> getContentClassification(row[1], row[2], row[3], filmContext(films, row[4], row[2], row[5])),
                (row, classificationResponse) -> {
                    System.out.println("Updating classification for id: " + row[0] + ", author_type: " + classificationResponse.getAuthorType());
                    updateClassification(conn, tableName, row[0], classificationResponse);
                });
    }

    private static void processClassificationReddit(Connection conn, String timestampColumn) throws SQLException {
        String sql = "SELECT id, title, text, keyword, author, entity, " + timestampColumn + " AS posted FROM reddit_posts" +
                " WHERE keyword IS NOT NULL AND TRIM(keyword) <> ''" +
                " AND sentiment_category = 'media.movie'" +
                " AND author_type IS NULL" +
                // Only relevant rows (score > 0) reach mentions; capped so the loop keeps cycling.
                " AND sentiment_score > 0" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST LIMIT " + PASS_LIMIT;
        List<String[]> batch = new ArrayList<>();
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                String title = rs.getString("title");
                String text = rs.getString("text");
                batch.add(new String[]{
                        rs.getString("id"),
                        (text != null && !text.trim().isEmpty()) ? title + "\n" + text : title,
                        rs.getString("keyword"),
                        rs.getString("author"),
                        rs.getString("entity"),
                        postDay(rs.getTimestamp("posted"))
                });
            }
        }
        if (batch.isEmpty()) return;
        Map<String, String> films = loadFilmContexts(conn);

        runLlmBatch("reddit_posts classification", batch,
                row -> getContentClassification(row[1], row[2], row[3], filmContext(films, row[4], row[2], row[5])),
                (row, classificationResponse) -> {
                    System.out.println("Updating classification for reddit_posts id: " + row[0] + ", author_type: " + classificationResponse.getAuthorType());
                    updateClassification(conn, "reddit_posts", row[0], classificationResponse);
                });
    }

    // Kept with this signature for YoutubeBacklogReclassifyBatch (reflection): classifies without film details.
    private static ClassificationResponse getContentClassification(String text, String keyword, String author) throws IOException {
        return getContentClassification(text, keyword, author, null);
    }

    private static ClassificationResponse getContentClassification(String text, String keyword, String author,
                                                                   String filmContext) throws IOException {
        return callClassificationApi(PROMPT_CLASSIFICATION_MOVIE_TEMPLATE, text, keyword, author, filmContext);
    }

    private static final String NO_FILM_CONTEXT = "Film details: not available - judge from the post alone.";

    /**
     * The film each tracked entity name stands for, as the {film_context} block of the classification prompt:
     * title, original title, language, release date, director, cast and genres, from tracked_releases (TMDB),
     * else managed_entities. The prompt uses it to tell the film apart from another work with the same name
     * (the Malayalam "Hail Mary" vs Hollywood's "Project Hail Mary" or 2Pac's song). Keyed by lower-cased
     * entity name. Read once per classification pass; an empty map if the query fails.
     */
    static Map<String, String> loadFilmContexts(Connection conn) {
        Map<String, String> out = new HashMap<>();
        String sql = "SELECT entity_name AS name, title, original_title, language, release_date, director, " +
                "context_terms AS cast_names, genres FROM tracked_releases " +
                "UNION ALL SELECT me.name, me.name, NULL, me.language, me.release_date, me.director, NULL, me.genre " +
                "FROM managed_entities me WHERE NOT EXISTS (SELECT 1 FROM tracked_releases t WHERE lower(t.entity_name) = lower(me.name))";
        try (Statement stmt = conn.createStatement(); ResultSet rs = stmt.executeQuery(sql)) {
            while (rs.next()) {
                String name = rs.getString("name");
                if (name == null || name.isBlank()) continue;
                StringBuilder b = new StringBuilder("Film details (use these to tell this film apart from any other film, ")
                        .append("series, book, song, game or person with the same name):\n");
                String title = rs.getString("title");
                String original = rs.getString("original_title");
                b.append("  - Title: ").append(title != null ? title : name);
                if (original != null && !original.isBlank() && !original.equalsIgnoreCase(title)) {
                    b.append(" (original title: ").append(original).append(")");
                }
                b.append("\n");
                String language = rs.getString("language");
                if (language != null && !language.isBlank()) {
                    b.append("  - Language: ").append(Character.toUpperCase(language.charAt(0)))
                            .append(language.substring(1)).append(" (an Indian film)\n");
                }
                appendLine(b, "Release date", rs.getString("release_date"));
                appendLine(b, "Director", rs.getString("director"));
                appendLine(b, "Cast", rs.getString("cast_names"));
                appendLine(b, "Genres", rs.getString("genres"));
                out.putIfAbsent(name.trim().toLowerCase(), b.toString().stripTrailing());
            }
        } catch (SQLException e) {
            System.err.println("Could not load film details for classification (" + e.getMessage()
                    + "); classifying without them.");
        }
        return out;
    }

    private static void appendLine(StringBuilder b, String label, String value) {
        if (value != null && !value.isBlank()) {
            b.append("  - ").append(label).append(": ").append(value.replace(",", ", ").replaceAll("\\s+", " ").trim()).append("\n");
        }
    }

    /**
     * The {film_context} block for a post: by its entity, else its keyword (YouTube stores the entity name there),
     * plus the day the post was written. The prompt checks it against the release date: a verdict on the whole
     * film written well before release is about some other work (Hollywood's "Project Hail Mary" reviews posted a
     * week before the Malayalam "Hail Mary" came out).
     */
    static String filmContext(Map<String, String> films, String entity, String keyword, String postDay) {
        String film = NO_FILM_CONTEXT;
        for (String key : new String[]{entity, keyword}) {
            if (key != null && films.containsKey(key.trim().toLowerCase())) {
                film = films.get(key.trim().toLowerCase());
                break;
            }
        }
        return postDay == null ? film : film + "\nThis post was written on: " + postDay;
    }

    /** yyyy-MM-dd of a post's timestamp, or null. */
    private static String postDay(Timestamp ts) {
        return ts == null ? null : ts.toLocalDateTime().toLocalDate().toString();
    }

    private static ClassificationResponse callClassificationApi(String promptTemplate, String text, String keyword, String author,
                                                                String filmContext) throws IOException {
        int maxRetries = 20;
        int retryCount = 0;
        int proseReplies = 0;
        while (true) {
            try (CloseableHttpClient httpClient = HttpClients.custom().setDefaultRequestConfig(HTTP_REQUEST_CONFIG).build()) {
                HttpPost httpPost = new HttpPost(LLM_URL);
                Gson gson = new Gson();

                if (promptTemplate == null) {
                    System.err.println("Classification prompt template is null for keyword: " + keyword);
                    return new ClassificationResponse();
                }

                // {film_context} before {text}, so a post that happens to contain the placeholder is left alone.
                String promptString = promptTemplate.replace("{keyword}", keyword)
                        .replace("{film_context}", filmContext != null ? filmContext : NO_FILM_CONTEXT)
                        .replace("{author}", author != null ? author : "")
                        .replace("{text}", text);
                PromptRequest payload = new PromptRequest(promptString);
                String jsonPayload = gson.toJson(payload);

                StringEntity entity = new StringEntity(jsonPayload, "UTF-8");
                httpPost.setEntity(entity);
                httpPost.setHeader("Accept", "application/json");
                httpPost.setHeader("Content-type", "application/json; charset=UTF-8");

                try (CloseableHttpResponse response = httpClient.execute(httpPost)) {
                    String responseString = EntityUtils.toString(response.getEntity());
                    System.out.println("Raw classification response from LLM: " + responseString);
                    int firstBrace = responseString.indexOf('{');
                    int lastBrace = responseString.lastIndexOf('}');

                    if (firstBrace == -1 || lastBrace == -1 || lastBrace <= firstBrace) {
                        if (isServiceError(response.getStatusLine().getStatusCode(), responseString)) {
                            // An error body (e.g. "Error from Ollama: 429"), not a classification - retry
                            // and, failing that, let the caller skip the row so it is classified later.
                            throw new IOException("LLM returned no JSON for classification (HTTP "
                                    + response.getStatusLine().getStatusCode() + "): " + abbreviate(responseString));
                        }
                        // A prose reply about the post itself: ask again quickly, then give up the
                        // same way as unparseable JSON below.
                        if (++proseReplies < MAX_PROSE_REPLIES) {
                            continue;
                        }
                        System.err.println("LLM replied without JSON " + MAX_PROSE_REPLIES + " times for classification: "
                                + abbreviate(responseString));
                        return new ClassificationResponse();
                    }

                    String jsonResponse = responseString.substring(firstBrace, lastBrace + 1);
                    try {
                        ClassificationResponse classificationResponse = gson.fromJson(jsonResponse, ClassificationResponse.class);
                        return classificationResponse != null ? classificationResponse : new ClassificationResponse();
                    } catch (JsonSyntaxException e) {
                        System.err.println("Failed to parse extracted classification JSON: " + jsonResponse);
                        return new ClassificationResponse();
                    }
                }
            } catch (IOException e) {
                if (++retryCount >= maxRetries) {
                    throw e;
                }
                System.err.println("LLM call failed (" + e.getMessage() + "). Retry " + retryCount + "/" + maxRetries + " in " + RETRY_WAIT_SECONDS + " seconds...");
                try {
                    Thread.sleep(TimeUnit.SECONDS.toMillis(RETRY_WAIT_SECONDS));
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted while waiting to retry", ie);
                }
            }
        }
    }

    private static void updateClassification(Connection conn, String tableName, String id, ClassificationResponse response) throws SQLException {
        String sql = "UPDATE " + tableName + " SET author_type = ?, content_intent = ?, predicted_region = ?, topic_category = ? WHERE id = ?";
        try (PreparedStatement pstmt = conn.prepareStatement(sql)) {
            pstmt.setString(1, response.getAuthorType());
            pstmt.setString(2, response.getContentIntent());
            pstmt.setString(3, response.getPredictedRegion());
            pstmt.setString(4, response.getTopicCategory());
            pstmt.setString(5, id);
            pstmt.executeUpdate();
        }
        if (INTENT_IRRELEVANT.equalsIgnoreCase(response.getContentIntent())) {
            invalidateIrrelevant(conn, tableName, id);
        }
    }

    /**
     * Marks posts the classifier says are not about the film (content_intent 'irrelevant') invalid, the way a
     * post the sentiment prompt rejects is: sentiment_score 0. Classification runs after scoring, so these
     * posts had a 1-50 score that the copier files as NEGATIVE, which sank generic-titled films' Whistles.
     * The copier copies any score > 0 into mentions every hour, so the post may already be there: its
     * mention and entity links are deleted here too, in the same transaction, rather than waiting for the
     * copier's next run (which also drops score-0 posts). With score 0 no later pass picks the post up again.
     * id null = every such post in the table; otherwise just that one. Returns the posts newly invalidated.
     */
    static int invalidateIrrelevant(Connection conn, String tableName, String id) throws SQLException {
        String only = id == null ? "" : " AND id = ?";
        String irrelevantIds = "SELECT id FROM " + tableName + " WHERE content_intent = '" + INTENT_IRRELEVANT + "'" + only;
        String[] sqls = {
                "DELETE FROM mention_entities WHERE mention_id IN (SELECT id FROM mentions WHERE platform = ? AND post_id IN (" + irrelevantIds + "))",
                "DELETE FROM mentions WHERE platform = ? AND post_id IN (" + irrelevantIds + ")",
                "UPDATE " + tableName + " SET sentiment_score = 0 WHERE content_intent = '" + INTENT_IRRELEVANT + "' AND sentiment_score > 0" + only,
        };
        boolean autoCommit = conn.getAutoCommit();
        conn.setAutoCommit(false);
        try {
            int[] counts = new int[sqls.length];
            for (int i = 0; i < sqls.length; i++) {
                try (PreparedStatement pstmt = conn.prepareStatement(sqls[i])) {
                    int idx = 1;
                    if (i < 2) pstmt.setString(idx++, MENTION_PLATFORM.get(tableName));
                    if (id != null) pstmt.setString(idx, id);
                    counts[i] = pstmt.executeUpdate();
                }
            }
            conn.commit();
            if (counts[1] > 0 || counts[2] > 0) {
                System.out.println("Invalidated " + counts[2] + " irrelevant " + tableName + " post(s)"
                        + (id != null ? " (id " + id + ")" : "") + "; removed " + counts[1] + " from mentions.");
            }
            return counts[2];
        } catch (SQLException e) {
            conn.rollback();
            throw e;
        } finally {
            conn.setAutoCommit(autoCommit);
        }
    }

    private static void processTableFilterInvalidPosts(Connection conn, String tableName, String timestampColumn) throws SQLException {
        // A YouTube comment rarely names the film itself; the video it sits under does, so the prompt
        // gets the video title first (the prompt's Keyword Absence and game-collision rules rely on it).
        boolean youtube = "youtube_comments".equals(tableName);
        String sql = "SELECT id, text, keyword, sentiment_category" + (youtube ? ", video_title" : "") +
                " FROM " + tableName + " WHERE sentiment_score IS NOT NULL AND sentiment_score > 0" +
                " AND NOT ('" + PASS_INVALID + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";//v2
//        String sql = "SELECT id, text, keyword, sentiment_category FROM " + tableName + " WHERE keyword = 'parasakthi' AND text LIKE '%oast%'";
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (text != null && !text.trim().isEmpty() && keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".invalid";
                        String videoTitle = youtube ? rs.getString("video_title") : null;
                        String input = (videoTitle == null || videoTitle.isBlank()) ? text
                                : "Video title: " + videoTitle + "\nComment: " + text;
                        SentimentResponse sentimentResponse = getAverageSentimentScore(input, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (invalid posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        if (isInvalidFlag(sentimentResponse)) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, tableName, id, sentimentResponse);
                        }
                        markPassDone(conn, tableName, id, PASS_INVALID);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for " + tableName + " ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static void processTableFilterPositivePosts(Connection conn, String tableName, String timestampColumn) throws SQLException {
        String sql = "SELECT id, text, keyword, sentiment_category FROM " + tableName + " WHERE sentiment_score IS NOT NULL AND sentiment_score >= 75" +
                " AND NOT ('" + PASS_POSITIVE + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";//v2
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (text != null && !text.trim().isEmpty() && keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".positive";
                        SentimentResponse sentimentResponse = getAverageSentimentScore(text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (positive posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        if (sentimentResponse.getPositivityScore() >= 75) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, tableName, id, sentimentResponse);
                        }
                        markPassDone(conn, tableName, id, PASS_POSITIVE);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for " + tableName + " ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static void processTableFilterNegativePosts(Connection conn, String tableName, String timestampColumn) throws SQLException {
        String sql = "SELECT id, text, keyword, sentiment_category FROM " + tableName + " WHERE sentiment_score IS NOT NULL AND sentiment_score <= 50" +
                " AND NOT ('" + PASS_NEGATIVE + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";//v2
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (text != null && !text.trim().isEmpty() && keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".negative";
                        SentimentResponse sentimentResponse = getAverageSentimentScore(text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (negative posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        // 1-50 = negative; 51-75 = the prompt found no opinion against the film, so the post
                        // moves up to neutral (before, a no-opinion post stuck here was saved as 50 = NEGATIVE).
                        double negScore = sentimentResponse.getPositivityScore();
                        if (negScore >= 1 && negScore <= 75) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, tableName, id, sentimentResponse);
                        }
                        markPassDone(conn, tableName, id, PASS_NEGATIVE);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for " + tableName + " ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static void processTableFilterNeutralPosts(Connection conn, String tableName, String timestampColumn) throws SQLException {
        String sql = "SELECT id, text, keyword, sentiment_category FROM " + tableName + " WHERE sentiment_score IS NOT NULL AND sentiment_score > 50 AND sentiment_score < 75" +
                " AND NOT ('" + PASS_NEUTRAL + "' = ANY(sentiment_passes))" +
                " ORDER BY " + timestampColumn + " DESC NULLS LAST";//v2
        try (Statement stmt = conn.createStatement();
             ResultSet rs = stmt.executeQuery(sql)) {

            while (rs.next()) {
                String id = rs.getString("id");
                String text = rs.getString("text");
                String keyword = rs.getString("keyword");
                String category = rs.getString("sentiment_category");

                if (text != null && !text.trim().isEmpty() && keyword != null && !keyword.trim().isEmpty()) {
                    try {
                        String tempCategory = category + ".neutral";
                        SentimentResponse sentimentResponse = getAverageSentimentScore(text, keyword, tempCategory);
                        System.out.println("Updating sentiment score for id (neutral posts): " + id + ", keyword: " + keyword + ", score: " + sentimentResponse.getPositivityScore());
                        if (sentimentResponse.getPositivityScore() > 50 && sentimentResponse.getPositivityScore() < 75) {
                            sentimentResponse.setCategory(category);
                            updateSentimentScore(conn, tableName, id, sentimentResponse);
                        }
                        markPassDone(conn, tableName, id, PASS_NEUTRAL);
                    } catch (IOException e) {
                        System.err.println("Error calling sentiment analysis API for " + tableName + " ID: " + id + ". " + e.getMessage());
                    }
                }
            }
        }
    }

    private static SentimentResponse getAverageSentimentScore(String text, String keyword, String category) throws IOException {
        SentimentResponse sentimentResponse = new SentimentResponse();
        HashMap<String, String> prompts = new HashMap<>();
        prompts.put("media.movie", PROMPT_MEDIA_MOVIE_TEMPLATE);
        prompts.put("media.movie.invalid", PROMPT_MEDIA_MOVIE_INVALID_TEMPLATE);
        prompts.put("media.movie.positive", PROMPT_MEDIA_MOVIE_POSITIVE_TEMPLATE);
        prompts.put("media.movie.negative", PROMPT_MEDIA_MOVIE_NEGATIVE_TEMPLATE);
        prompts.put("media.movie.neutral", PROMPT_MEDIA_MOVIE_NEUTRAL_TEMPLATE);
        prompts.put("media.celebrity", PROMPT_MEDIA_CELEBRITY_TEMPLATE);
        prompts.put("media.celebrity.invalid", PROMPT_MEDIA_CELEBRITY_INVALID_TEMPLATE);
        prompts.put("media.celebrity.positive", PROMPT_MEDIA_CELEBRITY_POSITIVE_TEMPLATE);
        prompts.put("media.celebrity.negative", PROMPT_MEDIA_CELEBRITY_NEGATIVE_TEMPLATE);
        prompts.put("media.celebrity.neutral", PROMPT_MEDIA_CELEBRITY_NEUTRAL_TEMPLATE);
        prompts.put("politics.politician", PROMPT_POLITICS_POLITICIAN_TEMPLATE);
        prompts.put("politics.campaign", PROMPT_POLITICS_CAMPAIGN_TEMPLATE);
        prompts.put("politics.party", PROMPT_POLITICS_PARTY_TEMPLATE);

        if ((category == null) || (category.equalsIgnoreCase("invalid"))) {
            category = "media.movie";
        }

        String prompt = prompts.get(category);
        System.out.println("Category: " + category);
        if (prompt == null) {
            System.out.println("Prompt is null for : " + category + " for keyword : " + keyword);
            return sentimentResponse;
        }

        sentimentResponse = callSentimentApi(prompt, text, keyword);
        int score = (int) Math.round(sentimentResponse.getPositivityScore());

        if (score < 0) {
            return sentimentResponse;
        }

        SentimentResponse finalSentimentResponse = new SentimentResponse();
        finalSentimentResponse.setCategory(category);
        finalSentimentResponse.setPositivityScore(score);
        finalSentimentResponse.setIsPromotional(sentimentResponse.getIsPromotional());

        return finalSentimentResponse;
    }

    private static SentimentResponse callSentimentApi(String promptTemplate, String text, String keyword) throws IOException {
        int maxRetries = 20;
        int retryCount = 0;
        int proseReplies = 0;
        while (true) {
            try (CloseableHttpClient httpClient = HttpClients.custom().setDefaultRequestConfig(HTTP_REQUEST_CONFIG).build()) {
                HttpPost httpPost = new HttpPost(LLM_URL);
                Gson gson = new Gson();

                if (promptTemplate == null) {
                    System.err.println("Prompt template is null for keyword: " + keyword);
                    SentimentResponse errorResponse = new SentimentResponse();
                    errorResponse.setPositivityScore(-1.0);
                    return errorResponse;
                }

                String promptString = promptTemplate.replace("{keyword}", keyword).replace("{text}", text);
                PromptRequest payload = new PromptRequest(promptString);
                String jsonPayload = gson.toJson(payload);

                StringEntity entity = new StringEntity(jsonPayload, "UTF-8");
                httpPost.setEntity(entity);
                httpPost.setHeader("Accept", "application/json");
                httpPost.setHeader("Content-type", "application/json; charset=UTF-8");

                try (CloseableHttpResponse response = httpClient.execute(httpPost)) {
                    String responseString = EntityUtils.toString(response.getEntity());
                    System.out.println("Raw response from LLM: " + responseString);
                    SentimentResponse sentimentResponse;
                    String jsonResponse = null;
                    int firstBrace = responseString.indexOf('{');
                    int lastBrace = responseString.lastIndexOf('}');

                    if (firstBrace != -1 && lastBrace != -1 && lastBrace > firstBrace) {
                        jsonResponse = responseString.substring(firstBrace, lastBrace + 1);
                    }

                    if (jsonResponse == null) {
                        if (isServiceError(response.getStatusLine().getStatusCode(), responseString)) {
                            // The call failed (e.g. aura-llm relays "Error from Ollama: 429" with
                            // HTTP 200), which says nothing about the post. Throw so the retry loop
                            // below backs off and, if it keeps failing, the caller skips the row
                            // WITHOUT saving a score or marking the pass done.
                            throw new IOException("LLM returned no JSON (HTTP " + response.getStatusLine().getStatusCode()
                                    + "): " + abbreviate(responseString));
                        }
                        // The model answered in prose instead (e.g. "Please provide the input post..."
                        // for an emoji-only or link-only post). That's about the post itself and
                        // repeats on retry, so try a couple more times quickly, then treat it like
                        // unparseable JSON below (irrelevant) instead of 20 retries 30s apart.
                        if (++proseReplies < MAX_PROSE_REPLIES) {
                            System.err.println("LLM replied without JSON (" + abbreviate(responseString) + "). Asking again ("
                                    + proseReplies + "/" + MAX_PROSE_REPLIES + ")...");
                            continue;
                        }
                        System.err.println("LLM replied without JSON " + MAX_PROSE_REPLIES + " times for keyword " + keyword
                                + "; treating the post as irrelevant.");
                        SentimentResponse irrelevant = new SentimentResponse();
                        irrelevant.setPositivityScore(-1.0);
                        return irrelevant;
                    }

                    try {
                        sentimentResponse = gson.fromJson(jsonResponse, SentimentResponse.class);
                    } catch (JsonSyntaxException e) {
                        System.err.println("Failed to parse extracted JSON: " + jsonResponse);
                        sentimentResponse = new SentimentResponse();
                        sentimentResponse.setPositivityScore(-1.0);
                        return sentimentResponse;
                    }

                    if (sentimentResponse == null) {
                        System.err.println("Failed to parse JSON response: " + jsonResponse);
                        return new SentimentResponse();
                    }
                    return sentimentResponse;
                }
            } catch (IOException e) {
                if (++retryCount >= maxRetries) {
                    throw e;
                }
                System.err.println("LLM call failed (" + e.getMessage() + "). Retry " + retryCount + "/" + maxRetries + " in " + RETRY_WAIT_SECONDS + " seconds...");
                try {
                    Thread.sleep(TimeUnit.SECONDS.toMillis(RETRY_WAIT_SECONDS));
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted while waiting to retry", ie);
                }
            }
        }
    }

    // Prose (non-JSON) replies allowed per post before it's treated as unparseable.
    private static final int MAX_PROSE_REPLIES = 3;

    // True when a no-JSON reply is a failed call rather than the model talking about the post:
    // a non-200 status, an empty body, or aura-llm's relayed error text ("Error from Ollama: 429",
    // "Internal Server Error: ...", "Bedrock Error: ...").
    private static boolean isServiceError(int statusCode, String body) {
        if (statusCode != 200 || body == null || body.isBlank()) {
            return true;
        }
        String b = body.trim();
        return b.startsWith("Error from") || b.startsWith("Internal Server Error") || b.startsWith("Bedrock Error")
                || b.startsWith("Error:");
    }

    private static String abbreviate(String s) {
        if (s == null) return "null";
        String oneLine = s.replaceAll("\\s+", " ").trim();
        return oneLine.length() <= 200 ? oneLine : oneLine.substring(0, 200) + "...";
    }

    private static boolean updateSentimentScore(Connection conn, String tableName, String id, SentimentResponse sentimentResponse) throws SQLException {
        int sentimentScore = (int) Math.round(sentimentResponse.getPositivityScore());
        if (sentimentScore > 100) {
            System.err.println("Skipping update for " + tableName + " ID: " + id + " - LLM returned out-of-range score: " + sentimentScore);
            return false;
        }
        sentimentScore = Math.max(sentimentScore, 0);
        String category = sentimentResponse.getCategory();
        Boolean isPromotional = sentimentResponse.getIsPromotional();
        String sql = "UPDATE " + tableName + " SET sentiment_score = ?, sentiment_category = ?" +
                (isPromotional != null ? ", is_promotional = ?" : "") +
                " WHERE id = ?";
        try (PreparedStatement pstmt = conn.prepareStatement(sql)) {
            int idx = 1;
            pstmt.setInt(idx++, sentimentScore);
            pstmt.setString(idx++, category);
            if (isPromotional != null) {
                pstmt.setBoolean(idx++, isPromotional);
            }
            pstmt.setString(idx, id);
            pstmt.executeUpdate();
        }
        return true;
    }

    private static class PromptRequest {
        private final String prompt;

        public PromptRequest(String prompt) {
            this.prompt = prompt;
        }

        public String getPrompt() {
            return prompt;
        }
    }

    private static class SentimentResponse {
        private String category;
        private double positivity_score;
        // Null means the prompt used for this call doesn't classify promotional content, so
        // updateSentimentScore leaves any previously-stored value untouched instead of
        // overwriting it with a default.
        private Boolean is_promotional;
        // The one-line reason the promotional prompts give (only printed, in dry runs).
        private String reason;

        SentimentResponse() {
            this.category = "invalid";
            this.positivity_score = 0;
        }

        public double getPositivityScore() {
            return positivity_score;
        }

        public String getCategory() {
            return category;
        }

        public Boolean getIsPromotional() {
            return is_promotional;
        }

        public String getReason() {
            return reason;
        }

        public void setCategory(String category) {
            this.category = category;
        }

        public void setPositivityScore(double positivityScore) {
            this.positivity_score = positivityScore;
        }

        public void setIsPromotional(Boolean isPromotional) {
            this.is_promotional = isPromotional;
        }
    }

    private static class ClassificationResponse {
        private String author_type;
        private String content_intent;
        private String predicted_region;
        private String topic_category;

        public String getAuthorType() {
            return author_type;
        }

        public String getContentIntent() {
            return content_intent;
        }

        public String getPredictedRegion() {
            return predicted_region;
        }

        public String getTopicCategory() {
            return topic_category;
        }
    }
}
