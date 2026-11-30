# Publishing this site on GitHub Pages — one-time setup (2 minutes)

GitHub does not let apps create workflow files, so this one file has to be
added by the repo owner (you) in the browser. Everything else is already here.

## Step 1 — Create the workflow file
1. In this repo, click **Add file → Create new file**.
2. Name it exactly: `.github/workflows/pages.yml`
3. Paste in the entire contents of the `pages.yml.txt` file in this repo.
4. Click **Commit changes**.

## Step 2 — Turn on Pages
1. Go to **Settings → Pages**.
2. Under **Build and deployment**, set **Source: GitHub Actions**.

## Step 3 — Open your site
The workflow runs automatically on that commit (watch the **Actions** tab).
When it's green, your site is live at:

**https://sadiebarker05-web.github.io/BODE/**

Every future push to `main` republishes it automatically.
