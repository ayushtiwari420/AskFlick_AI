import { Menu, MessageSquarePlus, PanelLeftOpen } from 'lucide-react'

export default function Header({
  section,
  pageTitle,
  isCollapsed,
  onToggleCollapse,
  isMobileMenuOpen,
  onOpenMobileMenu,
  showNewChatAction = false,
  onNewChat,
}) {
  return (
    <header className="flex h-12 shrink-0 items-center justify-between bg-[var(--color-outer)] px-3 md:px-4">
      <div className="flex min-w-0 items-center gap-2.5">
        {/* Mobile drawer trigger */}
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          aria-expanded={isMobileMenuOpen}
          aria-controls="mobile-nav-drawer"
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--color-ink)] transition-colors hover:bg-[var(--color-elevated)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] md:hidden"
        >
          <Menu className="h-4 w-4" aria-hidden="true" />
        </button>

        {/* Expand sidebar button in header when collapsed on tablet/desktop */}
        {isCollapsed && onToggleCollapse && (
          <button
            type="button"
            onClick={onToggleCollapse}
            title="Expand sidebar"
            aria-label="Expand sidebar"
            aria-expanded={false}
            className="hidden h-7 w-7 items-center justify-center rounded-lg text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] md:inline-flex"
          >
            <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
          </button>
        )}

        {/* Breadcrumb / current page title */}
        <nav
          aria-label="Breadcrumb"
          className="flex min-w-0 items-center gap-2 text-xs sm:text-[13px]"
        >
          {section && (
            <>
              <span className="hidden font-medium text-[var(--color-muted)] sm:inline">
                {section}
              </span>
              <span
                className="hidden text-[var(--color-muted)]/50 sm:inline"
                aria-hidden="true"
              >
                /
              </span>
            </>
          )}
          <h1 className="truncate font-semibold text-[var(--color-ink)]">
            {pageTitle}
          </h1>
        </nav>
      </div>

      {/* Contextual action */}
      <div className="flex items-center gap-2">
        {showNewChatAction && onNewChat && (
          <button
            type="button"
            onClick={onNewChat}
            className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 text-xs font-medium text-[var(--color-ink)] transition-colors hover:border-[var(--color-accent)]/50 hover:bg-[var(--color-elevated)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <MessageSquarePlus
              className="h-3.5 w-3.5 text-[var(--color-accent-secondary)]"
              aria-hidden="true"
            />
            <span>New Chat</span>
          </button>
        )}
      </div>
    </header>
  )
}
