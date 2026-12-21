import { useEffect, useRef, useState } from 'react'
import Header from './Header'
import Sidebar from './Sidebar'

export default function AppShell({
  section,
  pageTitle,
  fullHeight = false,
  showNewChatAction = false,
  onNewChat,
  children,
}) {
  const [isCollapsed, setIsCollapsed] = useState(false)
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false)

  const drawerRef = useRef(null)
  const scrollerRef = useRef(null)
  const sheetRef = useRef(null)

  const openMobileDrawer = async () => {
    const drawer = drawerRef.current
    const scroller = scrollerRef.current
    if (!drawer || !scroller) return

    if (!drawer.open) {
      drawer.showModal()
    }

    if (!CSS.supports('scroll-initial-target', 'nearest')) {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'instant' })
      await new Promise((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(resolve)),
      )
    }

    scroller.scrollTo({ left: 0, behavior: 'auto' })
  }

  const closeMobileDrawer = () => {
    const scroller = scrollerRef.current
    if (!scroller) return
    scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'auto' })
  }

  useEffect(() => {
    const drawer = drawerRef.current
    const scroller = scrollerRef.current
    const sheet = sheetRef.current
    if (!drawer || !scroller || !sheet) return

    let removeScrollListener = null
    if (!CSS.supports('animation-timeline: scroll()')) {
      const handleScroll = () => {
        if (!sheet.offsetWidth) return
        const ratio = Math.max(
          0,
          Math.min(1, 1 - scroller.scrollLeft / sheet.offsetWidth),
        )
        drawer.style.setProperty('--drawer-backdrop', String(ratio))
      }
      scroller.addEventListener('scroll', handleScroll, { passive: true })
      removeScrollListener = () =>
        scroller.removeEventListener('scroll', handleScroll)
    }

    const visibleThreshold = 1 / Math.max(window.innerWidth, 1)
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries.at(-1)
        if (!entry) return
        if (entry.intersectionRatio < visibleThreshold) {
          if (drawer.open) drawer.close()
          setIsMobileMenuOpen(false)
        }
        if (entry.intersectionRatio === 1) {
          setIsMobileMenuOpen(true)
        }
      },
      { root: drawer, threshold: [visibleThreshold, 1] },
    )
    observer.observe(sheet)

    const handleCancel = (event) => {
      if (event.cancelable) {
        event.preventDefault()
        closeMobileDrawer()
      }
    }
    drawer.addEventListener('cancel', handleCancel)

    return () => {
      observer.disconnect()
      drawer.removeEventListener('cancel', handleCancel)
      removeScrollListener?.()
    }
  }, [])

  const handleBackdropClick = (event) => {
    if (sheetRef.current && !sheetRef.current.contains(event.target)) {
      closeMobileDrawer()
    }
  }

  const toggleCollapse = () => setIsCollapsed((prev) => !prev)

  return (
    <div className="flex h-dvh overflow-hidden bg-[var(--color-outer)] text-[var(--color-ink)]">
      {/* External left navigation sidebar (desktop/tablet) */}
      <aside
        className={`hidden transition-[width] duration-200 ease-out md:flex md:h-dvh md:shrink-0 md:flex-col ${
          isCollapsed ? 'md:w-[60px]' : 'md:w-[248px]'
        }`}
      >
        <Sidebar collapsed={isCollapsed} onToggleCollapse={toggleCollapse} />
      </aside>

      {/* Mobile navigation drawer */}
      <dialog
        ref={drawerRef}
        id="mobile-nav-drawer"
        aria-label="Navigation drawer"
        onClick={handleBackdropClick}
        className="nav-drawer md:hidden"
      >
        <div ref={scrollerRef} className="nav-drawer-scroller">
          <div ref={sheetRef} className="nav-drawer-sheet">
            <Sidebar showCloseButton onNavigate={closeMobileDrawer} />
          </div>
        </div>
      </dialog>

      {/* Right outer column: external header + enclosed main workspace panel */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <Header
          section={section}
          pageTitle={pageTitle}
          isCollapsed={isCollapsed}
          onToggleCollapse={toggleCollapse}
          isMobileMenuOpen={isMobileMenuOpen}
          onOpenMobileMenu={openMobileDrawer}
          showNewChatAction={showNewChatAction}
          onNewChat={onNewChat}
        />

        {/* Enclosed rectangular main workspace panel */}
        <div className="mx-2.5 mb-2.5 flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-[10px] border border-[var(--color-border)] bg-[var(--color-canvas)] shadow-lg shadow-black/30 md:ml-0 md:mr-2.5 md:mb-2.5">
          {fullHeight ? (
            <main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto">
              {children}
            </main>
          ) : (
            <main className="min-h-0 min-w-0 flex-1 overflow-y-auto px-4 py-6 md:px-8 md:py-7">
              <div className="mx-auto w-full max-w-5xl">{children}</div>
            </main>
          )}
        </div>
      </div>
    </div>
  )
}
