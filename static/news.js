/**
 * MarketCausal AI - Financial News & Bullish Recommendations Client
 */

const state = {
  events: [],
  stats: null,
  filters: {
    search: '',
    rootCause: '',
    sentiment: '',
    minImpact: 0,
    ticker: '',
    sector: '',
    timeWindow: 'current_and_past_week',
    region: 'INDIA',
  },
  schedule: {
    mode: 'daily_8am',
    modeLabel: 'Daily at 8:00 AM IST (Pre-Market)',
    remainingSeconds: 0,
    nextRefreshFormatted: '--',
    lastRefreshFormatted: '--',
    targetTimeDisplay: '08:00 AM IST',
  },
  technicalScrips: [],
  technicalFilter: 'ALL',
  activeTab: 'feed',
  charts: { rootCauses: null, sectors: null },
};

const el = (id) => document.getElementById(id);

function esc(text) {
  const div = document.createElement('div');
  div.textContent = text == null ? '' : String(text);
  return div.innerHTML;
}

document.addEventListener('DOMContentLoaded', () => {
  setupEventListeners();
  loadDashboardData();
  initSchedulerTracking();
});

function setupEventListeners() {
  el('schedulerPillBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    el('schedulerDropdown').classList.toggle('show');
  });
  el('closeSchedulerDropdownBtn').addEventListener('click', () => {
    el('schedulerDropdown').classList.remove('show');
  });
  document.addEventListener('click', (e) => {
    const dd = el('schedulerDropdown');
    if (dd && !dd.contains(e.target) && !el('schedulerPillBtn').contains(e.target)) {
      dd.classList.remove('show');
    }
  });

  el('saveSchedulerBtn').addEventListener('click', async () => {
    const selected = document.querySelector('input[name="schedulerMode"]:checked');
    if (!selected) return;
    try {
      const res = await fetch('/api/news/schedule/configure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: selected.value }),
      });
      const data = await res.json();
      el('schedulerDropdown').classList.remove('show');
      showToast(`Schedule updated: ${data.current_schedule.mode_label}`);
      updateSchedulerUI(data.current_schedule);
    } catch (err) {
      showToast('Failed to update schedule: ' + err.message);
    }
  });

  el('tabFeed').addEventListener('click', () => switchTab('feed'));
  el('tabTechnical').addEventListener('click', () => switchTab('technical'));
  el('tabMatrix').addEventListener('click', () => switchTab('matrix'));
  el('tabAnalytics').addEventListener('click', () => switchTab('analytics'));

  document.querySelectorAll('.filter-tech-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-tech-btn').forEach((b) => b.classList.remove('active-green'));
      btn.classList.add('active-green');
      state.technicalFilter = btn.getAttribute('data-tech-filter') || 'ALL';
      renderBullishScrips();
    });
  });

  el('refreshTechnicalBtn').addEventListener('click', () => fetchBullishScrips(true));

  let searchTimer = null;
  el('globalSearchInput').addEventListener('input', (e) => {
    clearTimeout(searchTimer);
    const val = e.target.value.trim();
    el('clearSearchBtn').classList.toggle('show', val.length > 0);
    searchTimer = setTimeout(() => {
      state.filters.search = val;
      fetchEvents();
      updateFilterTagsUI();
    }, 260);
  });

  el('clearSearchBtn').addEventListener('click', () => {
    el('globalSearchInput').value = '';
    el('clearSearchBtn').classList.remove('show');
    state.filters.search = '';
    fetchEvents();
    updateFilterTagsUI();
  });

  document.querySelectorAll('.filter-rc-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-rc-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.filters.rootCause = btn.getAttribute('data-root-cause') || '';
      fetchEvents();
      updateFilterTagsUI();
    });
  });

  document.querySelectorAll('.filter-sent-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-sent-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.filters.sentiment = btn.getAttribute('data-sentiment') || '';
      fetchEvents();
      updateFilterTagsUI();
    });
  });

  el('filterMinImpact').addEventListener('change', (e) => {
    state.filters.minImpact = parseInt(e.target.value, 10) || 0;
    fetchEvents();
    updateFilterTagsUI();
  });

  el('filterTimeWindow').addEventListener('change', (e) => {
    state.filters.timeWindow = e.target.value;
    fetchEvents();
    fetchStats();
    updateFilterTagsUI();
  });

  el('filterRegion').addEventListener('change', (e) => {
    state.filters.region = e.target.value;
    fetchEvents();
    fetchStats();
    updateFilterTagsUI();
  });

  const resetFilters = () => {
    state.filters.search = '';
    state.filters.rootCause = '';
    state.filters.sentiment = '';
    state.filters.minImpact = 0;
    state.filters.ticker = '';
    state.filters.sector = '';
    state.filters.timeWindow = 'current_and_past_week';
    state.filters.region = 'INDIA';

    el('globalSearchInput').value = '';
    el('clearSearchBtn').classList.remove('show');
    el('filterMinImpact').value = '0';
    el('filterTimeWindow').value = 'current_and_past_week';
    el('filterRegion').value = 'INDIA';

    document.querySelectorAll('.filter-rc-btn').forEach((b, i) => b.classList.toggle('active', i === 0));
    document.querySelectorAll('.filter-sent-btn').forEach((b, i) => b.classList.toggle('active', i === 0));
    fetchEvents();
    fetchStats();
    updateFilterTagsUI();
  };

  el('resetAllFiltersBtn').addEventListener('click', resetFilters);
  el('resetFiltersEmptyBtn').addEventListener('click', resetFilters);

  el('refreshFeedsBtn').addEventListener('click', () => triggerLiveRefresh(false));
  el('exportJsonBtn').addEventListener('click', exportMarketIntelJson);

  el('customAnalyzeOpenBtn').addEventListener('click', () => {
    el('customAnalyzeModal').classList.add('show');
    el('customNewsInput').focus();
  });
  const closeCustom = () => {
    el('customAnalyzeModal').classList.remove('show');
    el('customResultContainer').classList.add('hidden');
    el('customResultContainer').innerHTML = '';
  };
  el('closeCustomModalBtn').addEventListener('click', closeCustom);
  el('cancelCustomModalBtn').addEventListener('click', closeCustom);

  document.querySelectorAll('.example-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      el('customNewsInput').value = btn.getAttribute('data-text') || '';
    });
  });
  el('runCustomAnalysisBtn').addEventListener('click', executeCustomAnalysis);

  const closeCausal = () => el('causalFlowModal').classList.remove('show');
  el('closeCausalModalBtn').addEventListener('click', closeCausal);
  el('closeCausalModalBtnBottom').addEventListener('click', closeCausal);
}

function switchTab(tabKey) {
  state.activeTab = tabKey;
  ['tabFeed', 'tabTechnical', 'tabMatrix', 'tabAnalytics'].forEach((id) =>
    el(id).classList.remove('active')
  );
  ['viewFeed', 'viewTechnical', 'viewMatrix', 'viewAnalytics'].forEach((id) =>
    el(id).classList.add('hidden')
  );

  if (tabKey === 'feed') {
    el('tabFeed').classList.add('active');
    el('viewFeed').classList.remove('hidden');
  } else if (tabKey === 'technical') {
    el('tabTechnical').classList.add('active');
    el('viewTechnical').classList.remove('hidden');
    renderBullishScrips();
  } else if (tabKey === 'matrix') {
    el('tabMatrix').classList.add('active');
    el('viewMatrix').classList.remove('hidden');
    renderCompanyMatrix();
  } else if (tabKey === 'analytics') {
    el('tabAnalytics').classList.add('active');
    el('viewAnalytics').classList.remove('hidden');
    renderAnalyticsCharts();
  }
}

async function loadDashboardData() {
  await Promise.all([fetchEvents(), fetchStats(), syncSchedulerStatus(), fetchBullishScrips(false)]);
}

function initSchedulerTracking() {
  syncSchedulerStatus();
  setInterval(() => {
    if (state.schedule.remainingSeconds > 0) {
      state.schedule.remainingSeconds -= 1;
      formatAndRenderCountdown();
    } else if (state.schedule.remainingSeconds === 0) {
      state.schedule.remainingSeconds = -1;
      handleScheduledRefreshTrigger();
    }
  }, 1000);
  setInterval(syncSchedulerStatus, 60000);
}

async function syncSchedulerStatus() {
  try {
    const res = await fetch('/api/news/schedule/status');
    const data = await res.json();
    updateSchedulerUI(data);
  } catch (err) {
    console.error('Scheduler status error:', err);
  }
}

function updateSchedulerUI(data) {
  state.schedule.mode = data.mode;
  state.schedule.modeLabel = data.mode_label;
  state.schedule.remainingSeconds = data.remaining_seconds;
  state.schedule.nextRefreshFormatted = data.next_refresh_formatted;
  state.schedule.lastRefreshFormatted = data.last_refresh_formatted;
  state.schedule.targetTimeDisplay = data.target_time_display;

  const radio = document.querySelector(`input[name="schedulerMode"][value="${data.mode}"]`);
  if (radio) radio.checked = true;

  el('popoverNextTime').textContent = data.next_refresh_formatted;
  el('bannerScheduleMode').textContent = data.mode_label;
  el('bannerLastUpdated').textContent = data.last_refresh_formatted;
  formatAndRenderCountdown();
}

function formatAndRenderCountdown() {
  const total = Math.max(0, state.schedule.remainingSeconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const cd =
    h > 0
      ? `${h}h ${String(m).padStart(2, '0')}m ${String(s).padStart(2, '0')}s`
      : `${String(m).padStart(2, '0')}m ${String(s).padStart(2, '0')}s`;

  el('schedulerCountdownDisplay').textContent =
    state.schedule.mode === 'daily_8am'
      ? `8:00 AM IST (${cd})`
      : `${state.schedule.targetTimeDisplay} (${cd})`;
  el('popoverCountdown').textContent = cd;
  el('bannerNextCrawl').textContent = `${state.schedule.nextRefreshFormatted} (${cd})`;
}

async function handleScheduledRefreshTrigger() {
  showToast('Scheduled refresh triggered: crawling financial wires...');
  await triggerLiveRefresh(true);
  await syncSchedulerStatus();
}

async function fetchEvents() {
  el('eventsLoading').classList.remove('hidden');
  el('emptyEventsState').classList.add('hidden');
  try {
    const params = new URLSearchParams();
    if (state.filters.search) params.append('search', state.filters.search);
    if (state.filters.rootCause) params.append('root_cause_cat', state.filters.rootCause);
    if (state.filters.sentiment) params.append('sentiment', state.filters.sentiment);
    if (state.filters.minImpact > 0) params.append('min_impact', state.filters.minImpact);
    if (state.filters.ticker) params.append('ticker', state.filters.ticker);
    if (state.filters.sector) params.append('sector', state.filters.sector);
    params.append('region', state.filters.region || 'INDIA');
    params.append('time_window', state.filters.timeWindow || 'current_and_past_week');

    const res = await fetch(`/api/news/events?${params.toString()}`);
    const data = await res.json();
    state.events = data.events || [];
    if (data.time_window_label) {
      el('bannerTimeWindow').textContent = `Current & Past Week (${data.time_window_label})`;
    }
    renderEventsList(state.events);
  } catch (err) {
    console.error('Failed to fetch events:', err);
    showToast('Error loading market events');
  } finally {
    el('eventsLoading').classList.add('hidden');
  }
}

async function fetchStats() {
  try {
    const params = new URLSearchParams({
      time_window: state.filters.timeWindow || 'current_and_past_week',
      region: state.filters.region || 'INDIA',
    });
    const res = await fetch(`/api/news/stats?${params.toString()}`);
    const data = await res.json();
    state.stats = data;

    el('kpiTotalEvents').textContent = data.total_events || 0;
    el('kpiHighImpact').textContent = data.high_impact_count || 0;

    const sent = data.sentiment_split || { bullish: 0, bearish: 0, volatile: 0 };
    el('kpiBullCount').textContent = `${sent.bullish} Bull`;
    el('kpiBearCount').textContent = `${sent.bearish} Bear`;
    el('kpiVolCount').textContent = `${sent.volatile} Mix`;

    const tot = sent.bullish + sent.bearish + sent.volatile || 1;
    const bullPct = Math.round((sent.bullish / tot) * 100);
    const bearPct = Math.round((sent.bearish / tot) * 100);
    const mixPct = Math.max(0, 100 - bullPct - bearPct);
    el('kpiSentimentBar').innerHTML = `
      <div style="width:${bullPct}%;background:var(--green)"></div>
      <div style="width:${mixPct}%;background:var(--amber)"></div>
      <div style="width:${bearPct}%;background:var(--red)"></div>
    `;

    if (data.root_causes) {
      const top = Object.entries(data.root_causes).sort((a, b) => b[1] - a[1])[0];
      el('kpiTopRootCause').textContent = top ? `${top[0]} (${top[1]})` : 'No active catalysts';
    }
    el('kpiTrackedCompanies').textContent = `${(data.top_companies || []).length} Entities`;
  } catch (err) {
    console.error('Stats error:', err);
  }
}

function renderEventsList(events) {
  const container = el('eventsContainer');
  container.innerHTML = '';
  if (!events || events.length === 0) {
    el('emptyEventsState').classList.remove('hidden');
    return;
  }
  el('emptyEventsState').classList.add('hidden');

  events.forEach((evt) => {
    const card = document.createElement('article');
    card.className = 'n-event-card';

    const sentClass =
      evt.overall_sentiment === 'BULLISH'
        ? 'badge-bullish'
        : evt.overall_sentiment === 'BEARISH'
        ? 'badge-bearish'
        : 'badge-volatile';

    const sevColor =
      evt.market_impact_score >= 8
        ? 'color:var(--red);border-color:rgba(255,107,107,.35)'
        : evt.market_impact_score >= 6
        ? 'color:var(--amber);border-color:rgba(255,217,61,.35)'
        : 'color:var(--green);border-color:rgba(56,211,153,.35)';

    const companiesHtml = (evt.affected_companies || [])
      .map((c) => {
        const badgeCls =
          c.impact === 'BULLISH'
            ? 'badge-bullish'
            : c.impact === 'BEARISH'
            ? 'badge-bearish'
            : 'badge-volatile';
        const sign = c.impact === 'BULLISH' ? '+' : c.impact === 'BEARISH' ? '-' : '~';
        const nseLink = c.nse_symbol
          ? `<a class="n-mini-link" href="/?ticker=${encodeURIComponent(c.nse_symbol)}">Screener &rarr;</a>
             <a class="n-mini-link" href="/quant/${encodeURIComponent(c.nse_symbol)}">Quant &rarr;</a>`
          : '';
        return `
          <div class="n-comp-card">
            <div class="n-comp-top">
              <div style="display:flex;align-items:center;gap:6px">
                <button type="button" class="n-ticker-btn ticker-filter-btn mono" data-ticker="${esc(c.ticker)}">${esc(c.ticker)}</button>
                <span style="font-size:.78rem;font-weight:700">${esc(c.name)}</span>
              </div>
              <span class="n-sent-badge mono ${badgeCls}" style="font-size:.66rem;padding:2px 7px">
                ${sign}${c.impact_score}/10 ${esc(c.impact)}
              </span>
            </div>
            <div class="n-comp-mech">${esc(c.transmission_mechanism)}</div>
            <div class="n-comp-foot mono">
              <span>${c.is_primary ? 'Primary Target' : 'Ripple Effect'} &bull; ${esc(c.exchange || 'NSE / BSE')}</span>
              <span style="display:flex;gap:4px">${nseLink}</span>
            </div>
          </div>
        `;
      })
      .join('');

    const rep = evt.detailed_report || {};
    const fmtDate = evt.published_at ? evt.published_at.replace('T', ' ').substring(0, 19) : 'Recent';

    card.innerHTML = `
      <div class="n-event-head">
        <div class="n-event-tags mono">
          <span class="n-pill n-pill-orange">${esc(evt.market_region || 'INDIA')}</span>
          <span class="n-pill">${esc(evt.source_name)}</span>
          <span style="font-size:.72rem;color:var(--muted)">${esc(fmtDate)}</span>
          <span class="n-pill" style="${sevColor}">Severity: ${evt.market_impact_score}/10</span>
        </div>
        <span class="n-sent-badge mono ${sentClass}">${esc(evt.overall_sentiment)}</span>
      </div>

      <div class="n-event-grid">
        <div>
          <a class="n-event-title" href="${esc(evt.source_url)}" target="_blank" rel="noopener noreferrer">${esc(evt.title)}</a>
          <p class="n-event-summary">${esc(evt.summary)}</p>

          <div class="n-root-box">
            <div class="n-root-head mono">
              <span>ROOT CAUSE:</span>
              <span class="n-pill n-pill-purple">${esc((evt.root_cause || {}).category)}</span>
            </div>
            <div class="n-root-driver">${esc((evt.root_cause || {}).headline_driver)}</div>
            <div class="n-root-mech">${esc((evt.root_cause || {}).underlying_mechanism)}</div>
          </div>

          <div class="n-report-box">
            <button type="button" class="n-report-btn toggle-report-btn" data-target="report-${esc(evt.id)}">
              <span>Detailed Intelligence Report (4-Part Breakdown)</span>
              <span class="report-chevron mono" style="color:var(--cyan);font-size:.72rem">&#9660; View Report</span>
            </button>
            <div id="report-${esc(evt.id)}" class="n-report-body">
              <div class="n-report-sec"><h5>1. What Happened</h5><p>${esc(rep.what_happened || evt.summary)}</p></div>
              <div class="n-report-sec"><h5>2. Fundamental Root Cause Driver</h5><p>${esc(rep.root_cause_breakdown || '')}</p></div>
              <div class="n-report-sec"><h5>3. Market Impact Rationale</h5><p>${esc(rep.market_reaction_rationale || evt.market_effect_summary)}</p></div>
              <div class="n-report-sec"><h5>4. Key Catalysts Ahead</h5><p class="mono">${esc(rep.key_catalysts_to_watch || '')}</p></div>
            </div>
          </div>
        </div>

        <div class="n-comp-panel">
          <div class="n-comp-panel-head mono">
            <span>Impacted Companies (${(evt.affected_companies || []).length})</span>
            <button type="button" class="n-mini-link view-blueprint-btn" data-id="${esc(evt.id)}" style="cursor:pointer">Causal Map &rarr;</button>
          </div>
          ${companiesHtml}
        </div>
      </div>
    `;
    container.appendChild(card);
  });

  document.querySelectorAll('.toggle-report-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = el(btn.getAttribute('data-target'));
      const chev = btn.querySelector('.report-chevron');
      const isOpen = target.classList.toggle('open');
      if (chev) chev.innerHTML = isOpen ? '&#9650; Collapse' : '&#9660; View Report';
    });
  });

  document.querySelectorAll('.ticker-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.filters.ticker = btn.getAttribute('data-ticker') || '';
      fetchEvents();
      updateFilterTagsUI();
    });
  });

  document.querySelectorAll('.view-blueprint-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-id');
      const evt = state.events.find((e) => e.id === id);
      if (evt) openCausalModal(evt);
    });
  });
}

function openCausalModal(evt) {
  el('modalEventTitle').textContent = evt.title;
  el('modalRootDriver').textContent = `${evt.root_cause.category} — ${evt.root_cause.headline_driver}`;
  el('modalRootMechanism').textContent = evt.root_cause.underlying_mechanism;
  el('modalPrecedent').textContent = evt.root_cause.historical_precedent
    ? `Precedent: ${evt.root_cause.historical_precedent}`
    : '';
  el('modalMarketEffect').textContent = evt.market_effect_summary;
  el('modalSectors').innerHTML = (evt.affected_sectors || [])
    .map((s) => `<span class="n-pill n-pill-orange mono">${esc(s)}</span>`)
    .join('');

  el('modalCompaniesList').innerHTML = (evt.affected_companies || [])
    .map((c) => {
      const badgeCls =
        c.impact === 'BULLISH'
          ? 'badge-bullish'
          : c.impact === 'BEARISH'
          ? 'badge-bearish'
          : 'badge-volatile';
      return `
        <div class="n-comp-card">
          <div class="n-comp-top">
            <div>
              <span class="n-pill n-pill-orange mono">${esc(c.ticker)}</span>
              <strong style="margin-left:6px">${esc(c.name)}</strong>
              <span class="mono" style="font-size:.7rem;color:var(--dim)">(${esc(c.exchange || c.sector)})</span>
            </div>
            <span class="n-sent-badge mono ${badgeCls}">${esc(c.impact)} (${c.impact_score}/10)</span>
          </div>
          <div style="font-size:.76rem;color:var(--muted);border-left:2px solid var(--orange);padding-left:8px">
            <strong>Causal Transmission:</strong> ${esc(c.transmission_mechanism)}
          </div>
        </div>
      `;
    })
    .join('');

  el('causalFlowModal').classList.add('show');
}

function renderCompanyMatrix() {
  const tbody = el('companyMatrixTbody');
  tbody.innerHTML = '';
  const list = (state.stats && state.stats.top_companies) || [];
  if (!list.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);text-align:center;padding:24px">No company impact data available.</td></tr>';
    return;
  }

  list.forEach((c) => {
    let netDir = 'BULLISH';
    let color = 'var(--green)';
    if (c.bearish > c.bullish) {
      netDir = 'BEARISH';
      color = 'var(--red)';
    } else if (c.volatile > c.bullish && c.volatile > c.bearish) {
      netDir = 'VOLATILE';
      color = 'var(--amber)';
    }

    const screenerAction = c.nse_symbol
      ? `<a class="n-mini-link" href="/?ticker=${encodeURIComponent(c.nse_symbol)}">Screener &rarr;</a>
         <a class="n-mini-link" href="/quant/${encodeURIComponent(c.nse_symbol)}">Quant &rarr;</a>`
      : '';

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono" style="font-weight:700;color:var(--orange)">${esc(c.ticker)}</td>
      <td style="font-weight:600">${esc(c.name)}</td>
      <td class="mono" style="color:var(--dim);font-size:.74rem">${esc(c.exchange || 'NSE / BSE')}</td>
      <td style="color:var(--muted)">${esc(c.sector)}</td>
      <td class="mono">${c.mentions}</td>
      <td class="mono" style="font-weight:700;color:${color}">${netDir}</td>
      <td class="mono">${c.avg_impact}/10</td>
      <td style="text-align:right;white-space:nowrap">
        <button type="button" class="n-mini-link matrix-filter-ticker" data-ticker="${esc(c.ticker)}" style="cursor:pointer">Filter News</button>
        ${screenerAction}
      </td>
    `;
    tbody.appendChild(tr);
  });

  document.querySelectorAll('.matrix-filter-ticker').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.filters.ticker = btn.getAttribute('data-ticker') || '';
      switchTab('feed');
      fetchEvents();
      updateFilterTagsUI();
    });
  });
}

async function fetchBullishScrips(forceRefresh = false) {
  try {
    const url = forceRefresh
      ? '/api/news/recommendations?refresh=true'
      : '/api/news/recommendations';
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.technicalScrips = data.scrips || [];
    el('tabRecBadge').textContent = `${state.technicalScrips.length} Picks`;
    renderBullishScrips();
    if (forceRefresh) {
      showToast(`Refreshed ${state.technicalScrips.length} recommendations with live Yahoo Finance quotes.`);
    }
  } catch (err) {
    console.error('Recommendations error:', err);
    if (forceRefresh) showToast('Failed to refresh recommendations: ' + err.message);
  }
}

function renderBullishScrips() {
  const container = el('technicalScripsContainer');
  container.innerHTML = '';

  const scrips = state.technicalScrips || [];
  let filtered = scrips;

  if (state.technicalFilter === 'HIGH_CONVICTION') {
    filtered = scrips.filter((s) => s.technical_score >= 8.8);
  } else if (state.technicalFilter === 'BREAKOUT') {
    filtered = scrips.filter(
      (s) =>
        s.chart_pattern.toLowerCase().includes('breakout') ||
        s.chart_pattern.toLowerCase().includes('high')
    );
  } else if (state.technicalFilter === 'POSTGRES') {
    filtered = scrips.filter((s) =>
      (s.recommendation_source || '').toLowerCase().includes('scanner')
    );
  } else if (state.technicalFilter === 'NEWS_SYNERGY') {
    filtered = scrips.filter((s) => Boolean(s.news_catalyst_synergy));
  } else if (state.technicalFilter !== 'ALL') {
    filtered = scrips.filter((s) =>
      s.sector.toLowerCase().includes(state.technicalFilter.toLowerCase())
    );
  }

  el('techScripsCountBadge').textContent = `${filtered.length} Bullish Picks • PostgreSQL + MarketCausal`;

  if (!filtered.length) {
    container.innerHTML =
      '<div class="n-card" style="text-align:center;padding:32px">No recommendations match this filter.</div>';
    return;
  }

  filtered.forEach((scrip) => {
    const card = document.createElement('article');
    card.className = 'n-rec-card';

    const criteriaHtml = (scrip.basis_criteria || [])
      .map((item) => {
        const badge =
          item.verdict === 'STRONG_BULLISH'
            ? '<span class="n-pill n-pill-green mono" style="font-size:.63rem">STRONG BULLISH</span>'
            : '<span class="n-pill n-pill-cyan mono" style="font-size:.63rem">BULLISH</span>';
        return `
          <div class="n-crit-box">
            <h6><span>${esc(item.indicator)}</span>${badge}</h6>
            <div class="n-crit-status mono">${esc(item.status)}</div>
            <div class="n-crit-detail">${esc(item.detail)}</div>
          </div>
        `;
      })
      .join('');

    const pos = scrip.price_change_pct >= 0;
    const chgCls = pos ? 'badge-bullish' : 'badge-bearish';
    const chgSign = pos ? '+' : '';
    const compTag =
      scrip.composite_score != null
        ? `<span class="n-pill n-pill-purple mono">Quant ${scrip.composite_score}/100 (${esc(scrip.composite_grade || '')})</span>`
        : '';

    card.innerHTML = `
      <div class="n-rec-head">
        <div style="display:flex;flex-direction:column;gap:7px">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <button type="button" class="n-ticker-btn scrip-filter-ticker mono" data-ticker="${esc(scrip.ticker)}">
              ${esc(scrip.exchange)}: ${esc(scrip.ticker)}
            </button>
            <strong style="font-size:1rem">${esc(scrip.name)}</strong>
            <span class="n-pill mono">${esc(scrip.sector)}</span>
            ${compTag}
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <span class="n-pill n-pill-green mono">${esc(scrip.chart_pattern)}</span>
            <span class="n-pill mono" style="color:var(--muted)">${esc(scrip.recommendation_source)} &bull; ${esc(scrip.last_updated)}</span>
          </div>
        </div>

        <div style="text-align:right;display:flex;flex-direction:column;align-items:flex-end;gap:6px">
          <div style="display:flex;align-items:baseline;gap:8px">
            <span class="n-rec-price mono">&#8377;${Number(scrip.current_price).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span>
            <span class="n-sent-badge mono ${chgCls}">${chgSign}${scrip.price_change_pct}%</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <span class="n-pill n-pill-green mono">Score ${scrip.technical_score}/10 &bull; ${esc(scrip.bullish_conviction)}</span>
            <a class="n-mini-link" href="/?ticker=${encodeURIComponent(scrip.nse_symbol)}">Screener &rarr;</a>
            <a class="n-mini-link" href="/quant/${encodeURIComponent(scrip.nse_symbol)}">Quant &rarr;</a>
          </div>
        </div>
      </div>

      <div class="n-rec-basis">
        <div class="mono" style="font-size:.69rem;color:var(--orange);font-weight:700;text-transform:uppercase;margin-bottom:3px">Core Basis of Bullish Judgment</div>
        <div>${esc(scrip.primary_basis_summary)}</div>
      </div>

      <div class="n-rec-criteria-grid">${criteriaHtml}</div>

      <div class="n-setup-box">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:.74rem" class="mono">
          <strong style="color:var(--cyan);text-transform:uppercase">Tactical Swing Trade Setup</strong>
          <span style="color:var(--green);font-weight:700">Risk:Reward &bull; ${esc(scrip.trade_setup.risk_reward)}</span>
        </div>
        <div class="n-setup-grid mono">
          <div class="n-setup-cell"><small>Entry Zone</small><strong>${esc(scrip.trade_setup.entry_zone)}</strong></div>
          <div class="n-setup-cell" style="border-color:rgba(56,211,153,.3)"><small style="color:var(--green)">Target 1</small><strong style="color:var(--green)">${esc(scrip.trade_setup.target_1)}</strong></div>
          <div class="n-setup-cell" style="border-color:rgba(56,211,153,.3)"><small style="color:var(--green)">Target 2</small><strong style="color:var(--green)">${esc(scrip.trade_setup.target_2)}</strong></div>
          <div class="n-setup-cell" style="border-color:rgba(255,107,107,.3)"><small style="color:var(--red)">Stop Loss</small><strong style="color:var(--red)">${esc(scrip.trade_setup.stop_loss)}</strong></div>
        </div>
      </div>

      ${
        scrip.news_catalyst_synergy
          ? `<div style="font-size:.78rem;background:var(--surface-alt);border:1px solid var(--border-soft);border-radius:10px;padding:10px 12px;color:var(--muted)">
               <strong style="color:var(--text)">News Catalyst Synergy:</strong> ${esc(scrip.news_catalyst_synergy)}
             </div>`
          : ''
      }
    `;

    container.appendChild(card);
  });

  document.querySelectorAll('.scrip-filter-ticker').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.filters.ticker = btn.getAttribute('data-ticker') || '';
      switchTab('feed');
      fetchEvents();
      updateFilterTagsUI();
    });
  });
}

function renderAnalyticsCharts() {
  if (!state.stats) return;
  const rcCanvas = el('rootCausesChart');
  if (rcCanvas && state.stats.root_causes) {
    if (state.charts.rootCauses) state.charts.rootCauses.destroy();
    state.charts.rootCauses = new Chart(rcCanvas, {
      type: 'doughnut',
      data: {
        labels: Object.keys(state.stats.root_causes),
        datasets: [
          {
            data: Object.values(state.stats.root_causes),
            backgroundColor: ['#00d2ff', '#7a5cff', '#38d399', '#fb923c', '#ff6b6b', '#ffd93d', '#a78bfa'],
            borderColor: '#12121a',
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'right',
            labels: { color: '#8b90a0', font: { size: 11 }, boxWidth: 12 },
          },
        },
      },
    });
  }

  const secCanvas = el('sectorExposureChart');
  if (secCanvas && state.stats.sector_distribution) {
    if (state.charts.sectors) state.charts.sectors.destroy();
    state.charts.sectors = new Chart(secCanvas, {
      type: 'bar',
      data: {
        labels: Object.keys(state.stats.sector_distribution),
        datasets: [
          {
            label: 'Events Affecting Sector',
            data: Object.values(state.stats.sector_distribution),
            backgroundColor: '#00d2ff',
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: '#8b90a0', font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: '#8b90a0', precision: 0 }, grid: { color: '#1e1e2e' } },
        },
      },
    });
  }
}

async function triggerLiveRefresh(isSilent = false) {
  if (!isSilent) {
    el('refreshBtnText').textContent = 'Crawling Wires...';
    el('refreshIcon').classList.add('spin');
    el('refreshFeedsBtn').disabled = true;
  }
  try {
    const res = await fetch('/api/news/refresh', { method: 'POST' });
    const data = await res.json();
    if (data.status === 'success') {
      if (!isSilent) {
        showToast(`Polled ${data.sources_polled} wires — ${data.new_events_ingested} new events stored in PostgreSQL.`);
      }
      await loadDashboardData();
    }
  } catch (err) {
    if (!isSilent) showToast('Feed crawl failed: ' + err.message);
  } finally {
    if (!isSilent) {
      el('refreshBtnText').textContent = 'Crawl News Wires';
      el('refreshIcon').classList.remove('spin');
      el('refreshFeedsBtn').disabled = false;
    }
  }
}

async function executeCustomAnalysis() {
  const text = el('customNewsInput').value.trim();
  if (text.length < 8) {
    showToast('Please enter a complete market headline or snippet.');
    return;
  }
  el('customSpinner').classList.remove('hidden');
  el('runCustomAnalysisBtn').disabled = true;
  try {
    const res = await fetch('/api/news/analyze-custom', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error(await res.text());
    const evt = await res.json();
    const box = el('customResultContainer');
    box.classList.remove('hidden');
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <strong style="color:var(--green);font-size:.78rem">Stored in PostgreSQL &amp; Added to Feed</strong>
        <span class="n-pill n-pill-orange mono">Severity: ${evt.market_impact_score}/10</span>
      </div>
      <div style="font-weight:700;margin-bottom:4px">${esc(evt.title)}</div>
      <div style="font-size:.78rem;color:var(--muted)"><strong>Root Cause:</strong> ${esc(evt.root_cause.category)} &bull; ${esc(evt.root_cause.headline_driver)}</div>
      <div style="font-size:.78rem;color:var(--text);margin-top:6px"><strong>Impacted:</strong> ${(evt.affected_companies || []).map((c) => `${esc(c.ticker)} (${esc(c.impact)})`).join(', ')}</div>
    `;
    showToast('Custom headline analyzed and persisted.');
    await loadDashboardData();
  } catch (err) {
    showToast('Analysis failed: ' + err.message);
  } finally {
    el('customSpinner').classList.add('hidden');
    el('runCustomAnalysisBtn').disabled = false;
  }
}

function exportMarketIntelJson() {
  const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(state.events, null, 2));
  const a = document.createElement('a');
  a.href = dataStr;
  a.download = `MarketCausal_Intel_${new Date().toISOString().slice(0, 10)}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  showToast('MarketCausal intel JSON exported.');
}

function updateFilterTagsUI() {
  const tags = [];
  if (state.filters.search) tags.push(`Search: "${state.filters.search}"`);
  if (state.filters.ticker) tags.push(`Ticker: ${state.filters.ticker}`);
  if (state.filters.rootCause) tags.push(`Cause: ${state.filters.rootCause}`);
  if (state.filters.sentiment) tags.push(`Bias: ${state.filters.sentiment}`);
  if (state.filters.minImpact > 0) tags.push(`Min Impact: >=${state.filters.minImpact}`);
  if (state.filters.timeWindow === 'all') tags.push('Horizon: All Archive');
  if (state.filters.region !== 'INDIA') tags.push(`Region: ${state.filters.region}`);

  if (tags.length) {
    el('activeFilterTags').classList.remove('hidden');
    el('filterLabelBadge').textContent = tags.join(' • ');
  } else {
    el('activeFilterTags').classList.add('hidden');
  }
}

function showToast(msg) {
  const toast = el('toastNotification');
  el('toastMessage').textContent = msg;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), 3800);
}
