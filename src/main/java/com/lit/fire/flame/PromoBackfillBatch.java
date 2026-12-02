package com.lit.fire.flame;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.List;

// One-off backfill of the promotional check (SentimentAnalysis.processPromotional, pass "promo_v2")
// over every post already scored, without restarting the main service. Safe to run beside the main
// service: each post is checked once, and a post both pick up is just checked twice.
//
// The LLM manages ~50-100 posts a minute, so films whose Whistle the check matters most for go first:
// films releasing within 21 days either side of today, smallest first (a small film's score is the
// easiest for a paid campaign to fake, and it sits nearest the 500-genuine-post bar). Then everything
// else, newest first.
//   mvn -o compile exec:java -Dexec.mainClass=com.lit.fire.flame.PromoBackfillBatch [-Dllm.parallelism=16]
public class PromoBackfillBatch {
    private static final String[][] TABLES = {
            {"x_posts", "created_at", "text"},
            {"instagram_posts", "timestamp", "text"},
            {"youtube_comments", "published_at",
                    "CASE WHEN video_title IS NULL OR TRIM(video_title) = '' THEN text ELSE video_title || E'\\n' || text END"},
            {"reddit_posts", "created_at",
                    "CASE WHEN text IS NULL OR TRIM(text) = '' THEN title ELSE title || E'\\n' || text END"},
    };

    public static void main(String[] args) throws Exception {
        long start = System.currentTimeMillis();
        int total = 0;
        try (Connection conn = DriverManager.getConnection(SentimentAnalysis.DB_URL, SentimentAnalysis.USER, SentimentAnalysis.PASS)) {
            List<Long> films = new ArrayList<>();
            List<String> names = new ArrayList<>();
            try (Statement stmt = conn.createStatement();
                 ResultSet rs = stmt.executeQuery("SELECT e.id, e.name FROM managed_entities e JOIN mention_entities me" +
                         " ON me.managed_entity_id = e.id WHERE e.release_date BETWEEN current_date - 21 AND current_date + 21" +
                         " GROUP BY e.id, e.name ORDER BY count(*)")) {
                while (rs.next()) {
                    films.add(rs.getLong(1));
                    names.add(rs.getString(2));
                }
            }
            for (int i = 0; i < films.size(); i++) {
                int n;
                do {
                    n = 0;
                    for (String[] t : TABLES) n += SentimentAnalysis.processPromotional(conn, t[0], t[1], t[2], films.get(i));
                    total += n;
                } while (n > 0);
                System.out.println("PROMO BACKFILL: " + names.get(i) + " done (" + (i + 1) + "/" + films.size() + "), "
                        + total + " checked, " + (System.currentTimeMillis() - start) / 1000 + "s");
            }
            while (true) {
                int n = 0;
                for (String[] t : TABLES) n += SentimentAnalysis.processPromotional(conn, t[0], t[1], t[2]);
                total += n;
                System.out.println("PROMO BACKFILL: " + total + " checked, " + (System.currentTimeMillis() - start) / 1000 + "s");
                if (n == 0) break;
            }
        }
        System.out.println("PROMO BACKFILL DONE: " + total + " posts");
        System.exit(0);
    }
}
