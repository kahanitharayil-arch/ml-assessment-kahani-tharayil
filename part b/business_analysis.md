Part B: Business Case Analysis

Scenario: Promotion Effectiveness at a Fashion Retail Chain

The goal is to determine which promotion should be deployed in each store each month to maximise the number of items sold.

B1. Problem Formulation

(a) Machine Learning Formulation

I approached this problem as a supervised learning task, where the goal is to predict how effective a given promotion will be at a specific store in a given month.

Target Variable:
The target variable is number of items sold (sales volume) for a store–promotion–month combination.
Candidate Input Features:
I would include a mix of store-level, promotion-level, and temporal features:
Store characteristics: store size, location type (urban / semi-urban / rural), monthly footfall
Market conditions: local competition density, customer demographics
Promotion type: Flat Discount, BOGO, Free Gift, Category-Specific Offer, Loyalty Points Bonus (encoded categorically)
Time-based features: month, seasonality indicators, holiday periods
Historical performance: past sales volume for similar promotions at the same store

Type of ML Problem:
This is best formulated as a regression problem, since the target (items sold) is a continuous numerical value.

The justification is that we are not just choosing a category, but predicting a quantitative outcome for each promotion. Once we predict sales volume for all five promotions, we can select the promotion with the highest predicted value, effectively turning regression outputs into a decision-making tool.

(b) Why Items Sold is a Better Target than Revenue

I found that using items sold (sales volume) is more reliable than total revenue for this problem.

Revenue can be misleading because it is influenced by:

Price variations across products
Discount depth (e.g., heavy discounts reduce revenue but may increase units sold)
Product mix differences between stores

For example, a promotion like BOGO may significantly increase the number of items sold but reduce total revenue per unit. If we optimise for revenue alone, we might incorrectly conclude that such promotions are ineffective.

On the other hand, items sold directly measures customer response to the promotion, which is exactly what the business is trying to optimise.

It reflects demand generation rather than pricing effects
It is more consistent across stores with different pricing structures
It aligns better with objectives like clearing inventory or increasing customer engagement

Broader Principle:
This illustrates that in real-world ML projects, the target variable must align closely with the actual business objective. A poorly chosen target (even if commonly used, like revenue) can lead to biased or misleading model outcomes. Selecting the right target requires understanding both the data and the business context, not just availability of metrics.

(c) Alternative Modelling Strategy

I would not rely on a single global model for all 50 stores, because stores in different locations behave very differently.

Instead, I would propose a hierarchical (multi-level) or segmented modelling approach.

One practical strategy is:

Cluster stores into similar groups (e.g., urban high-footfall, rural low-footfall, etc.)
Train separate models for each cluster

Alternatively:

Use a mixed-effects (hierarchical) model that includes:
Global patterns (shared across all stores)
Store-specific or region-specific effects

Justification:

Promotions do not have uniform effects across all contexts
A global model may average out important local patterns
Segment-specific models capture heterogeneity in customer behavior
This leads to more accurate and actionable predictions

In my view, this approach balances generalisation and local adaptation, which is critical in a retail setting with diverse store environments.


B2. Data and EDA Strategy
(a) Data Joining and Dataset Design

The four raw tables available are transactions, store attributes, promotion details, and calendar. My objective was to combine these into a single modelling dataset that directly supports the business decision.

I defined the final dataset at the grain of:
one row = one store × one month × one promotion

This is the appropriate level because the company ultimately needs to decide which promotion to run for each store in each month, not at an individual transaction level.

I started with the transactions table, since it is the most granular source of data. From there, I aggregated the data to the monthly store–promotion level.

The most important aggregation I created was:

Total items sold → this becomes the target variable

In addition to this, I included several supporting aggregations to capture sales behaviour more comprehensively:

Total sales revenue
Number of transactions
Average basket size (items per transaction)
Number of unique customers (if available)
Average selling price per item (if available)

Once the aggregation was complete, I enriched the dataset by joining the remaining tables:

I joined the store attributes table using store_id, which added features such as location type (urban/semi-urban/rural), store size, competition density, and customer demographics.
I joined the promotion details table using promotion_id or promotion_type, which introduced information about the type of promotion and any additional attributes like discount depth or duration.
I joined the calendar table using date information. If working at the transaction level initially, I would join by transaction_date and then aggregate. Alternatively, I could aggregate first and join using a year–month key.

From the calendar table, I engineered time-based features such as:

Number of weekends in the month
Festival or holiday flags
Total holiday count
Seasonal indicators

Finally, the dataset would include the target variable (items_sold) along with store features, promotion features, calendar features, and ideally historical lag features (e.g., previous month’s sales). This ensures the dataset is both decision-aligned and information-rich before modelling.

(b) Exploratory Data Analysis (EDA)

Before building any model, I carried out structured EDA to understand promotion effectiveness, store-level variation, time patterns, and data quality.

Boxplot of items_sold by promotion type
I used a boxplot to compare the distribution of items sold across different promotions.

I looked for differences in median sales, spread, and presence of outliers.
This helped me identify which promotions tend to perform better and whether some are highly variable.
Based on this, I could decide if transformations or robust models were needed.

Monthly time series of average items_sold
I plotted items sold over time at a monthly level.

I looked for seasonality, long-term trends, and spikes during festivals or holidays.
This confirmed the importance of time-aware modelling and justified features like month, season, and festival indicators.
It also helped detect any structural changes or demand shifts over time.

Comparison by store segment (location type / store size)
I compared sales across different store segments using grouped plots.

I examined whether urban, semi-urban, and rural stores behaved differently, and how store size impacted performance.
This analysis helped determine whether segmentation or interaction features (e.g., promotion × location type) were necessary.

Correlation heatmap for numerical features
I analysed correlations between variables such as footfall, competition density, and items sold.

I looked for strong relationships with the target and potential multicollinearity between predictors.
This informed feature selection and helped avoid redundant inputs in simpler models.

Pivot table / heatmap of items_sold by store segment and promotion
I created a pivot-style summary where rows represented store segments and columns represented promotion types.

I looked for whether the “best” promotion varied by store type.
This directly supported the business objective and showed whether a single global strategy would fail.
It also reinforced the need for interaction terms or segmented models.

Missing values and outlier checks
I examined missing data and used distributions/boxplots for key variables.

I checked for missing values in features like footfall or competition density.
I identified extreme values in items sold that could indicate data issues.
This guided imputation strategies and potential outlier treatment to improve model stability.

Overall, the EDA phase helped me move from raw data to informed modelling decisions, ensuring that the model reflects real-world patterns rather than assumptions.

(c) Handling Promotion Imbalance

I observed that around 80% of transactions occur without any promotion, indicating a strong imbalance between promotion and no-promotion cases.

This imbalance can affect the model in several ways:

The model may learn baseline (no-promotion) behaviour very well, but struggle to accurately learn promotion effects
It may underestimate the true uplift from promotions
Predictions for less frequent promotion types may become noisy or unreliable

To address this, I would take a structured approach:

I would create a clear feature indicating promotion vs no promotion, while also treating “no promotion” as a valid category.
I would evaluate model performance separately for promotion and no-promotion cases, and also across individual promotion types where possible.
If necessary, I would apply weighting or resampling techniques on the training data to ensure promotion cases are sufficiently represented.
Most importantly, I would compare predicted sales under each promotion against the no-promotion baseline, since the real business decision is whether a promotion performs better than doing nothing.

This ensures that the model does not just predict sales accurately, but also provides reliable insights into promotion effectiveness, which is the core objective of the problem.


B3. Model Evaluation and Deployment
(a) Train-Test Split, Metrics, and Why Random Split Is Wrong

Because I am working with monthly store-level data over three years, I would use a time-based train-test split rather than a random split.

My approach would be:

sort the dataset chronologically by month
use the earliest 80% of months for training
use the latest 20% of months for testing

This respects the real business setting, where the model is trained on past data and then used to predict future months. Since the company will make promotion decisions for upcoming months, the evaluation should reflect that same sequence.

A random split is inappropriate here because it can leak future patterns into the training set. For example, if the model sees December demand patterns from later years during training, it may look unrealistically strong on the test set. That would give an overly optimistic estimate of performance and would not reflect how the model would behave in production.

If possible, I would go one step further and use a rolling or walk-forward validation setup during model selection. That means training on an earlier block of months, validating on the next block, and then shifting forward. This gives a more realistic estimate of how well the model generalises across time.

For evaluation metrics, I would use:

MAE (Mean Absolute Error): this tells me, on average, how many items the model is off by. I like this because it is easy to explain to the business.
RMSE (Root Mean Squared Error): this penalises larger errors more heavily, so it is useful if big prediction mistakes are especially costly.
R² score: this shows how much of the variation in items sold the model explains. It is useful as a general fit measure, but I would not rely on it alone.
MAPE or WAPE: these are helpful if the business wants error expressed as a percentage, although I would be careful with very small actual values because percentage errors can become unstable.

In this business context, I would interpret the metrics as follows:

low MAE means the predicted sales volume is close to the true sales volume
low RMSE means the model is not making large mistakes on some stores or months
high R² means the model is capturing important patterns in promotion response
low WAPE/MAPE means the prediction error is small relative to the scale of sales

Overall, I would focus most on MAE and RMSE because the business is trying to choose the promotion that leads to the highest number of items sold, so prediction accuracy in actual units matters most.

(b) Explaining Different Recommendations for the Same Store in Different Months

If the model recommends Loyalty Points Bonus for Store 12 in December but Flat Discount in March, I would investigate this using feature importance and also local explanation methods.

First, I would look at the global feature importance to see which variables the model relies on most overall. For example, the model may be strongly influenced by:

month or seasonality
festival flags
competition density
store location type
promotion type
historical sales patterns

That would tell me which factors matter most in general.

Then, to explain the different recommendations for the same store in different months, I would compare the input features for December and March for Store 12. I would check whether December has:

more festivals or holidays
higher seasonal demand
stronger customer response to loyalty-based offers
different footfall or market conditions

and whether March has:

weaker seasonality
different purchase behaviour
better response to price-based promotions like Flat Discount

This would help me show that the recommendation is not random. It is based on how the store’s expected response changes under different conditions.

To make the explanation more convincing for the marketing team, I would present:

the predicted items sold under each promotion for each month
the top drivers behind each prediction
a simple comparison showing why one promotion is expected to outperform another in that month

In practice, I would likely use SHAP values or a similar explainability method, because feature importance alone is often too coarse. SHAP would let me explain why the model thinks Loyalty Points Bonus works better in December while Flat Discount is stronger in March.

My communication to the marketing team would be simple:
the store is the same, but the context is different, and the model is reacting to seasonality, calendar effects, and store-specific response patterns. That makes the recommendations month-dependent rather than store-dependent alone.

(c) End-to-End Deployment and Monitoring

Because the model needs to generate recommendations every month for all 50 stores without retraining each time, I would set up a repeatable deployment pipeline.

1. Saving the model

After training, I would save:

the trained model object
the preprocessing pipeline
the feature list and feature engineering logic
the label encoding or category mapping for promotions
the version number and training period used

I would package the full pipeline so that the exact same transformations used during training are applied during prediction. That avoids train–serve mismatch.

2. Preparing new monthly data

At the start of each month, I would collect the latest data for all stores, including:

store attributes
updated calendar information
current month indicators
recent historical sales features, if available
promotion options available for that month

Then I would apply the same preprocessing steps:

clean missing values
encode categorical variables
create monthly and calendar features
generate any lagged or rolling features using past months only

After that, I would run the model on each store under each promotion scenario and predict the expected items sold. The promotion with the highest predicted value would be recommended for that store.

3. Serving the recommendations

I would automate the process so that at the beginning of each month:

the new data is loaded
predictions are generated for all 50 stores
the best promotion for each store is written into a report or dashboard
the marketing team receives the recommendations in a usable format
4. Monitoring performance

I would put monitoring in place at two levels:

Data monitoring

check whether new monthly inputs look similar to training data
monitor missing values, unusual footfall levels, unusual competition density, or shifted customer demographics
track whether certain promotions or store types are becoming underrepresented

Model monitoring

compare predicted items sold with actual items sold once the month ends
track MAE, RMSE, and WAPE over time
watch for performance drift across store segments and promotion types
compare actual uplift from promotions against the no-promotion baseline
5. Detecting when retraining is needed

I would trigger retraining if:

prediction error increases consistently over several months
the data distribution shifts significantly
a new seasonality pattern appears
new promotions are introduced
store behaviour changes after a major business event, such as expansion, rebranding, or competitor entry

In short, I would treat deployment as a monthly prediction pipeline, not a one-time model. The model should be saved with its preprocessing steps, fed fresh monthly data in the same format, and monitored continuously so the business knows when it is still reliable and when it needs retraining.