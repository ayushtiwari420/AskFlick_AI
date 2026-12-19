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
    <header className="flex h-12 shrink-0 items-center justify-between border-b border-[#E9E6DF] bg-[#F8F7F4] px-4 md:px-6">
      <div className="flex min-w-0 items-center gap-2">
        {/* Mobile drawer trigger */}
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          aria-expanded={isMobileMenuOpen}
          aria-controls="mobile-nav-drawer"
          className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[#E9E6DF] bg-white text-[#24231F] transition-colors hover:bg-[#F0EEE9] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936] md:hidden"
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
            className="hidden h-7 w-7 items-center justify-center rounded-md text-[#858078] transition-colors hover:bg-[#F0EEE9] hover:text-[#24231F] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936] md:inline-flex"
          >
            <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
          </button>
        )}

        {/* Breadcrumb / current page title */}
        <nav
          aria-label="Breadcrumb"
          className="flex min-w-0 items-center gap-1.5 text-[13px]"
        >
          {section && (
            <>
              <span className="hidden text-[#858078] sm:inline">{section}</span>
              <span
                className="hidden text-[#858078]/60 sm:inline"
                aria-hidden="true"
              >
                /
              </span>
            </>
          )}
          <h1 className="truncate text-[13px] font-medium text-[#24231F]">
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
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-white px-2.5 text-xs font-medium text-[#24231F] transition-colors hover:bg-[#F0EEE9] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <MessageSquarePlus
              className="h-3.5 w-3.5 text-[#E87936]"
              aria-hidden="true"
            />
            <span>New Chat</span>
          </button>
        )}
      </div>
    </header>
  )
}
