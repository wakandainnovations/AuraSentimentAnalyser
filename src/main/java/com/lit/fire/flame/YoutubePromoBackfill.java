package com.lit.fire.flame;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.List;

// Re-checks every scored YouTube comment with the YouTube promotional check
// (SentimentAnalysis.processPromotionalYoutube, pass "promo_yt_v3"), which judges the comment alone
// instead of its video title. Safe beside the main service: each comment is checked once.
// Films releasing within 21 days of today go first, smallest first, then everything else, newest first.
//   mvn -o compile exec:java -Dexec.mainClass=com.lit.fire.flame.YoutubePromoBackfill [-Dllm.parallelism=16]
// Dry run on one film (prints old -> new verdicts, writes nothing):
//   mvn -o compile exec:java -Dexec.mainClass=com.lit.fire.flame.YoutubePromoBackfill -Dexec.args="9000060 dry"
public class YoutubePromoBackfill {
    public static void main(String[] args) throws Exception {
        long start = System.currentTimeMillis();
        int total = 0;
        try (Connection conn = DriverManager.getConnection(SentimentAnalysis.DB_URL, SentimentAnalysis.USER, SentimentAnalysis.PASS)) {
            if (args.length > 0) {
                boolean dry = args.length > 1 && args[1].equals("dry");
                // A dry run writes nothing, so it would see the same rows again: one batch only.
                total = SentimentAnalysis.processPromotionalYoutube(conn, Long.parseLong(args[0]), dry);
                System.out.println("YT PROMO: " + total + " checked" + (dry ? " (dry run)" : ""));
                System.exit(0);
            }
            List<Long> films = new ArrayList<>();
            List<String> names = new ArrayList<>();
            try (Statement stmt = conn.createStatement();
                 ResultSet rs = stmt.executeQuery("SELECT e.id, e.name FROM managed_entities e JOIN mention_entities me" +
                         " ON me.managed_entity_id = e.id JOIN mentions m ON m.id = me.mention_id AND m.platform = 'YOUTUBE'" +
                         " WHERE e.release_date BETWEEN current_date - 21 AND current_date + 21" +
                         " GROUP BY e.id, e.name ORDER BY count(*)")) {
                while (rs.next()) {
                    films.add(rs.getLong(1));
                    names.add(rs.getString(2));
                }
            }
            for (int i = 0; i < films.size(); i++) {
                int n;
                do {
                    n = SentimentAnalysis.processPromotionalYoutube(conn, films.get(i), false);
                    total += n;
                } while (n > 0);
                System.out.println("YT PROMO BACKFILL: " + names.get(i) + " done (" + (i + 1) + "/" + films.size() + "), "
                        + total + " checked, " + (System.currentTimeMillis() - start) / 1000 + "s");
            }
            int n;
            do {
                n = SentimentAnalysis.processPromotionalYoutube(conn, null, false);
                total += n;
                System.out.println("YT PROMO BACKFILL: " + total + " checked, " + (System.currentTimeMillis() - start) / 1000 + "s");
            } while (n > 0);
        }
        System.out.println("YT PROMO BACKFILL DONE: " + total + " comments");
        System.exit(0);
    }
}
