library(tidyverse)
library(DataExplorer)
library(GGally)
library(scales)
library(forcats)

train = vroom::vroom("train.csv")

glimpse(train)

summary(train$loss)
quantile(train$loss,
         probs = c(0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1),
         na.rm = TRUE)

train <- train %>%
  mutate(log_loss = log1p(loss))   # log(1 + loss)

plot_missing(train)

p_loss <- ggplot(train, aes(x = loss)) +
  geom_histogram(bins = 100) +
  scale_x_continuous(labels = scales::comma) +
  labs(
    title = "Distribution of loss",
    x = "Loss",
    y = "Count"
  ) +
  theme_minimal()

p_log_loss <- ggplot(train, aes(x = log_loss)) +
  geom_histogram(bins = 60) +
  labs(
    title = "Distribution of log(1 + loss)",
    x = "log(1 + loss)",
    y = "Count"
  ) +
  theme_minimal()

print(p_loss)
print(p_log_loss)

cont_cols <- train %>%
  select(starts_with("cont")) %>%
  names()

train %>%
  select(all_of(cont_cols)) %>%
  summary()

cont_long <- train %>%
  select(all_of(cont_cols)) %>%
  pivot_longer(cols = everything(),
               names_to = "feature",
               values_to = "value")

p_cont_hist <- ggplot(cont_long, aes(x = value)) +
  geom_histogram(bins = 30) +
  facet_wrap(~ feature, scales = "free") +
  labs(
    title = "Distributions of continuous features",
    x = "Value",
    y = "Count"
  ) +
  theme_minimal()

print(p_cont_hist)

cont_corr_data <- train %>%
  select(all_of(c(cont_cols, "log_loss")))

cont_corr <- cor(cont_corr_data, use = "complete.obs")
print(round(cont_corr["log_loss", ], 3))

ggcorr(
  data = cont_corr_data,
  label = TRUE,
  label_round = 2,
  hjust = 0.9,
  size = 3
) +
  ggtitle("Correlation among continuous features and log_loss")

cat_cols <- train %>%
  select(starts_with("cat")) %>%
  names()

cat_card <- train %>%
  summarise(across(all_of(cat_cols), n_distinct)) %>%
  pivot_longer(cols = everything(),
               names_to = "feature",
               values_to = "n_levels") %>%
  arrange(desc(n_levels))

print(head(cat_card, 20))
print(summary(cat_card$n_levels))

p_cat_card <- cat_card %>%
  slice_max(order_by = n_levels, n = 30) %>%
  ggplot(aes(x = reorder(feature, n_levels), y = n_levels)) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Number of levels (top 30 categorical features)",
    x = "Categorical feature",
    y = "Number of levels"
  ) +
  theme_minimal()

print(p_cat_card)

plot_cat_vs_loss <- function(df, var, min_count = 100, top_n = 20) {
  df %>%
    group_by(.data[[var]]) %>%
    summarise(
      mean_loss = mean(loss),
      median_loss = median(loss),
      n = n(),
      .groups = "drop"
    ) %>%
    filter(n >= min_count) %>%                 # drop super-rare levels
    arrange(desc(mean_loss)) %>%
    slice_head(n = top_n) %>%
    mutate(level = fct_reorder(as.factor(.data[[var]]), mean_loss)) %>%
    ggplot(aes(x = level, y = mean_loss)) +
    geom_col() +
    coord_flip() +
    labs(
      title = paste("Mean loss by", var),
      x = var,
      y = "Mean loss"
    ) +
    theme_minimal()
}

example_cats <- c("cat1", "cat2", "cat3", "cat116")

for (v in example_cats) {
  if (v %in% names(train)) {
    print(plot_cat_vs_loss(train, v, min_count = 100, top_n = 20))
  }
}

cont_loss_corr <- train %>%
  select(all_of(c(cont_cols, "log_loss"))) %>%
  cor(use = "complete.obs") %>%
  .["log_loss", cont_cols] %>%
  sort(decreasing = TRUE)

print(cont_loss_corr)

top_conts <- names(cont_loss_corr)[1:4]

for (v in top_conts) {
  p <- ggplot(train, aes(x = .data[[v]], y = log_loss)) +
    geom_point(alpha = 0.1) +
    geom_smooth(se = FALSE) +
    labs(
      title = paste("log(1 + loss) vs", v),
      x = v,
      y = "log(1 + loss)"
    ) +
    theme_minimal()
  print(p)
}

#create_report(train, y = "loss")
