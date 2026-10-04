[1mdiff --git a/app/streamlit_app.py b/app/streamlit_app.py[m
[1mindex d5353f1..e639f3a 100644[m
[1m--- a/app/streamlit_app.py[m
[1m+++ b/app/streamlit_app.py[m
[36m@@ -8016,39 +8016,44 @@[m [melif page == "📑 Report":[m
             "Current dataset",[m
         )[m
 [m
[31m-        # -------------------------------------------------[m
[31m-        # WELL DETECTION[m
[31m-        # -------------------------------------------------[m
[32m+[m[32m            # -------------------------------------------------[m
[32m+[m[32m            # WELL DETECTION[m
[32m+[m[32m            # -------------------------------------------------[m
 [m
         well_column = next([m
[31m-            ([m
[31m-                column[m
[31m-                for column in [[m
[31m-                    "WELL",[m
[31m-                    "Well",[m
[31m-                    "well",[m
[31m-                ][m
[31m-                if column in df.columns[m
[31m-            ),[m
[31m-            None,[m
[31m-        )[m
[32m+[m[32m                ([m
[32m+[m[32m                    column[m
[32m+[m[32m                    for column in [[m
[32m+[m[32m                        "WELL",[m
[32m+[m[32m                        "Well",[m
[32m+[m[32m                        "well",[m
[32m+[m[32m                        "WELL_NAME",[m
[32m+[m[32m                        "Well_Name",[m
[32m+[m[32m                        "well_name",[m
[32m+[m[32m                        "WELLNAME",[m
[32m+[m[32m                        "WellName",[m
[32m+[m[32m                    ][m
[32m+[m[32m                    if column in df.columns[m
[32m+[m[32m                ),[m
[32m+[m[32m                None,[m
[32m+[m[32m            )[m
 [m
         if well_column is not None:[m
 [m
[31m-            wells = ([m
[31m-                df[well_column][m
[31m-                .dropna()[m
[31m-                .astype(str)[m
[31m-                .str.strip()[m
[31m-                .unique()[m
[31m-                .tolist()[m
[31m-            )[m
[32m+[m[32m                wells = ([m
[32m+[m[32m                    df[well_column][m
[32m+[m[32m                    .dropna()[m
[32m+[m[32m                    .astype(str)[m
[32m+[m[32m                    .str.strip()[m
[32m+[m[32m                    .unique()[m
[32m+[m[32m                    .tolist()[m
[32m+[m[32m                )[m
 [m
[31m-            wells = sorted(wells)[m
[32m+[m[32m                wells = sorted(wells)[m
 [m
         else:[m
 [m
[31m-            wells = [][m
[32m+[m[32m                wells = [][m
 [m
         # -------------------------------------------------[m
         # DEPTH DETECTION[m
[36m@@ -8976,10 +8981,19 @@[m [melif page == "📑 Report":[m
 [m
             plot_df = df.copy()[m
 [m
[31m-            if well_column is not None:[m
[32m+[m[32m            # Use well information only if the detected well column[m
[32m+[m[32m            # still exists in the current plotting dataframe.[m
[32m+[m[32m            current_well_column = ([m
[32m+[m[32m                well_column[m
[32m+[m[32m                if well_column is not None[m
[32m+[m[32m                and well_column in plot_df.columns[m
[32m+[m[32m                else None[m
[32m+[m[32m            )[m
[32m+[m
[32m+[m[32m            if current_well_column is not None:[m
 [m
                 available_wells = ([m
[31m-                    plot_df[well_column][m
[32m+[m[32m                    plot_df[current_well_column][m
                     .dropna()[m
                     .astype(str)[m
                     .str.strip()[m
[36m@@ -9000,7 +9014,7 @@[m [melif page == "📑 Report":[m
                     )[m
 [m
                     plot_df = plot_df[[m
[31m-                        plot_df[well_column][m
[32m+[m[32m                        plot_df[current_well_column][m
                         .astype(str)[m
                         .str.strip()[m
                         == selected_well[m
